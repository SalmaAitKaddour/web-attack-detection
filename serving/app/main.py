"""main.py - API FastAPI de détection d'attaques web (Random Forest gelé).

Le modèle n'est jamais réentraîné ici : l'API recharge l'artefact gelé
``random_forest.joblib`` (SHA-256 vérifié), lit son seuil, normalise la requête
comme à l'entraînement (``normalize_request``), extrait les 39 features
handcrafted (``extract_features``) puis compare la probabilité d'injection au
seuil gelé.

Variable d'environnement :
  MODEL_PATH : chemin du ``random_forest.joblib`` gelé
               (défaut : ``models/random_forest.joblib``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, model_validator

from src.features.handcrafted import FEATURE_NAMES, extract_features
from src.preprocessing.normalize import normalize_request

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "random_forest.joblib"
DEFAULT_PREDICTION_LOG_PATH = ROOT / "monitoring" / "logs" / "predictions.jsonl"
_LOG_LOCK = threading.Lock()
# Empreinte du Random Forest gelé (voir reports/model_freeze.md).
EXPECTED_RF_SHA256 = "BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17"
FREEZE_TAG = "v1-freeze"
REGISTERED_MODEL_NAME = "web-attack-random-forest"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


@dataclass(frozen=True)
class FrozenModel:
    """Random Forest gelé + seuil lu dans l'artefact."""

    model: Any
    threshold: float
    sha256: str
    positive_index: int
    path: Path


def load_frozen_model(model_path: Path) -> FrozenModel:
    """Charge le modèle gelé, vérifie son SHA-256 et son format ; échoue sinon."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modèle gelé introuvable : {model_path}. "
            "Définir MODEL_PATH vers le random_forest.joblib du gel v1-freeze."
        )

    digest = sha256_file(model_path)
    if digest != EXPECTED_RF_SHA256:
        raise ValueError(
            "Le modèle n'est pas le Random Forest gelé v1-freeze.\n"
            f"  SHA-256 obtenu  : {digest}\n"
            f"  SHA-256 attendu : {EXPECTED_RF_SHA256}\n"
            "Définir MODEL_PATH vers le random_forest.joblib du gel."
        )

    try:
        payload = joblib.load(model_path)
    except TypeError as exc:
        # Le pickle du gel a été créé par scikit-learn 1.6.1 (Python 3.11).
        raise RuntimeError(
            "Chargement impossible : ce modèle a été sérialisé avec "
            "scikit-learn 1.6.1. Lancer l'API avec Python 3.11 + "
            "scikit-learn 1.6.1 (pas scikit-learn 1.10)."
        ) from exc

    if not isinstance(payload, dict) or not {"clf", "threshold"} <= set(payload):
        raise ValueError(
            f"Format d'artefact inattendu dans {model_path} : clés attendues "
            "'clf' et 'threshold'."
        )

    clf = payload["clf"]
    feature_names = tuple(str(name) for name in payload.get("feature_names", ()))
    if feature_names != FEATURE_NAMES:
        raise ValueError(
            "Les features de l'artefact ne correspondent pas à FEATURE_NAMES "
            "(ordre ou contenu différent) : modèle non conforme au gel."
        )

    classes = [int(c) for c in getattr(clf, "classes_", [])]
    if 1 not in classes:
        raise ValueError(f"Classe positive 1 absente des classes du modèle : {classes}")

    threshold = float(payload["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Seuil invalide dans l'artefact : {threshold}")

    return FrozenModel(
        model=clf,
        threshold=threshold,
        sha256=digest,
        positive_index=classes.index(1),
        path=model_path,
    )


def score_text(frozen: FrozenModel, normalized_text: str) -> tuple[int, float]:
    """Renvoie (label, P(injection)) pour un texte déjà normalisé.

    label = 1 si score >= seuil gelé, sinon 0.
    """
    features = extract_features([normalized_text])  # forme (1, 39)
    probabilities = frozen.model.predict_proba(features)[0]
    score = float(probabilities[frozen.positive_index])
    label = int(score >= frozen.threshold)
    return label, score


def prediction_log_path() -> Path | None:
    """Chemin du journal JSONL ; ``PREDICTION_LOG_PATH=""`` désactive le log."""
    raw = os.environ.get("PREDICTION_LOG_PATH")
    if raw is None:
        return DEFAULT_PREDICTION_LOG_PATH
    raw = raw.strip()
    if not raw:
        return None
    return Path(raw)


def write_prediction_log(record: dict[str, Any], path: Path | None = None) -> None:
    """Ajoute une ligne JSON au journal ; une erreur d'écriture ne casse pas /predict."""
    target = prediction_log_path() if path is None else path
    if target is None:
        return
    try:
        line = json.dumps(record, ensure_ascii=False)
        with _LOG_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError as exc:
        logger.warning("Écriture du log de prédiction impossible (%s) : %s", target, exc)


class PredictRequest(BaseModel):
    """Requête d'analyse : soit ``text`` déjà normalisé, soit les champs bruts."""

    text: str | None = Field(
        default=None,
        description="Requête déjà normalisée (method + url + body, minuscules).",
    )
    method: str | None = Field(
        default=None, description="Méthode HTTP brute, par exemple GET ou POST."
    )
    url: str | None = Field(
        default=None,
        description="URL ou chemin brut, par exemple /rest/products/search?q=apple.",
    )
    body: str | None = Field(
        default=None, description="Corps brut (formulaire ou JSON), optionnel."
    )

    @model_validator(mode="after")
    def check_source(self) -> "PredictRequest":
        raw_fields = (
            self.method is not None or self.url is not None or self.body is not None
        )
        if self.text is not None and raw_fields:
            raise ValueError(
                "Utiliser soit 'text' (normalisé), soit 'method'/'url'/'body' "
                "(brut), pas les deux."
            )
        if self.text is None and self.url is None:
            raise ValueError(
                "Fournir 'text' ou bien 'url' (avec éventuellement 'method' et 'body')."
            )
        if self.text is not None and not self.text.strip():
            raise ValueError("'text' ne doit pas être vide.")
        if self.text is None and not self.url.strip():
            raise ValueError("'url' ne doit pas être vide.")
        return self


class PredictResponse(BaseModel):
    label: int = Field(description="1 = injection détectée, 0 = requête normale.")
    score: float = Field(description="Probabilité d'injection P(classe = 1).")
    threshold: float = Field(description="Seuil gelé v1-freeze lu dans l'artefact.")


class HealthResponse(BaseModel):
    status: str
    model: str
    freeze_tag: str
    model_sha256: str
    threshold: float
    n_features: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    app.state.frozen = load_frozen_model(model_path)
    yield


app = FastAPI(title="Web Attack Detection API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    frozen: FrozenModel = request.app.state.frozen
    return HealthResponse(
        status="ok",
        model=REGISTERED_MODEL_NAME,
        freeze_tag=FREEZE_TAG,
        model_sha256=frozen.sha256,
        threshold=frozen.threshold,
        n_features=len(FEATURE_NAMES),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    started = time.perf_counter()
    frozen: FrozenModel = request.app.state.frozen
    if req.text is not None:
        input_mode = "text"
        normalized = req.text
    else:
        input_mode = "raw"
        normalized = normalize_request(req.method, req.url, req.body)
    label, score = score_text(frozen, normalized)
    latency_ms = (time.perf_counter() - started) * 1000.0
    tokens = normalized.split()
    write_prediction_log(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": uuid.uuid4().hex,
            "model": REGISTERED_MODEL_NAME,
            "model_sha256": frozen.sha256,
            "threshold": frozen.threshold,
            "label": label,
            "score": round(score, 6),
            "latency_ms": round(latency_ms, 3),
            "input_mode": input_mode,
            "method": tokens[0] if tokens else "",
            "text_length": len(normalized),
            "text_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        }
    )
    return PredictResponse(
        label=label,
        score=round(score, 6),
        threshold=frozen.threshold,
    )
