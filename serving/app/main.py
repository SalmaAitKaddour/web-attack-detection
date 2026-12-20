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
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, model_validator

from src.features.handcrafted import FEATURE_NAMES, extract_features
from src.preprocessing.normalize import normalize_request

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "random_forest.joblib"
DEFAULT_PREDICTION_LOG_PATH = ROOT / "monitoring" / "logs" / "predictions.jsonl"
DEFAULT_FEEDBACK_LOG_PATH = ROOT / "monitoring" / "logs" / "feedback.jsonl"
_LOG_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
# Empreinte du Random Forest gelé (voir reports/model_freeze.md).
EXPECTED_RF_SHA256 = "BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17"
FREEZE_TAG = "v1-freeze"
REGISTERED_MODEL_NAME = "web-attack-random-forest"
MODEL_ALIAS = "v1-freeze"
MODEL_SOURCES = ("file", "mlflow", "registry", "auto")

# --- Métriques Prometheus -----------------------------------------------------
HTTP_REQUESTS_TOTAL = Counter(
    "web_attack_http_requests_total",
    "Nombre de requêtes HTTP traitées par l'API.",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "web_attack_http_request_duration_seconds",
    "Durée de traitement des requêtes HTTP de l'API (secondes).",
    ["method", "path"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PREDICTIONS_TOTAL = Counter(
    "web_attack_predictions_total",
    "Nombre de prédictions servies par /predict et /predict/batch.",
    ["label", "model_source"],
)
PREDICTION_SCORE = Histogram(
    "web_attack_prediction_score",
    "Distribution des scores P(injection) renvoyés par l'API.",
    buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "web_attack_prediction_latency_seconds",
    "Latence de calcul d'une prédiction (secondes).",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
FEEDBACK_TOTAL = Counter(
    "web_attack_feedback_total",
    "Labels terrain enregistrés via /feedback.",
    ["true_label"],
)
MODEL_INFO = Gauge(
    "web_attack_model_info",
    "Informations sur le modèle gelé chargé par l'API.",
    ["model", "freeze_tag", "model_source", "model_version", "model_sha256"],
)
MODEL_THRESHOLD = Gauge(
    "web_attack_model_threshold",
    "Seuil de décision gelé du modèle chargé.",
)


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
    source: str = "file"
    model_version: str | None = None


def _validate_frozen_model(
    clf: Any,
    threshold: Any,
    feature_names: tuple[str, ...],
    sha256: str,
    path: Path,
    source: str,
    model_version: str | None = None,
) -> FrozenModel:
    """Valide le seuil, les features et les classes du modèle gelé."""
    if tuple(str(name) for name in feature_names) != FEATURE_NAMES:
        raise ValueError(
            "Les features de l'artefact ne correspondent pas à FEATURE_NAMES "
            "(ordre ou contenu différent) : modèle non conforme au gel."
        )
    n_features = getattr(clf, "n_features_in_", None)
    if n_features is not None and int(n_features) != len(FEATURE_NAMES):
        raise ValueError(
            f"Le modèle attend {int(n_features)} features au lieu de "
            f"{len(FEATURE_NAMES)} : modèle non conforme au gel."
        )
    classes = [int(c) for c in getattr(clf, "classes_", [])]
    if 1 not in classes:
        raise ValueError(f"Classe positive 1 absente des classes du modèle : {classes}")
    threshold_value = float(threshold)
    if not 0.0 <= threshold_value <= 1.0:
        raise ValueError(f"Seuil invalide dans l'artefact : {threshold_value}")
    return FrozenModel(
        model=clf,
        threshold=threshold_value,
        sha256=sha256,
        positive_index=classes.index(1),
        path=path,
        source=source,
        model_version=model_version,
    )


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
    return _validate_frozen_model(
        clf=clf,
        threshold=payload["threshold"],
        feature_names=feature_names,
        sha256=digest,
        path=model_path,
        source="file",
    )


def load_frozen_model_from_registry(
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = MODEL_ALIAS,
    tracking_uri: str | None = None,
) -> FrozenModel:
    """Charge le RF gelé depuis le MLflow Model Registry (alias ``v1-freeze``).

    Nécessite le paquet ``mlflow`` (optionnel : hors image API minimale). Le tag
    de version ``model_sha256`` doit correspondre au gel v1-freeze et le seuil
    est lu dans les tags/paramètres de la version.
    """
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError as exc:
        raise RuntimeError(
            "MLflow n'est pas installé : impossible de charger depuis le Model Registry."
        ) from exc

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
    else:
        client = MlflowClient()

    version = client.get_model_version_by_alias(model_name, alias)
    raw_tags = getattr(version, "tags", None) or {}
    if isinstance(raw_tags, dict):
        tags = dict(raw_tags)
    else:
        tags = {
            str(getattr(tag, "key", "")): getattr(tag, "value", None)
            for tag in raw_tags
        }
    params: dict[str, Any] = {}
    model_sha = str(tags.get("model_sha256", "")).upper()
    threshold = tags.get("threshold")
    if not model_sha or threshold is None:
        run = client.get_run(version.run_id)
        run_params = getattr(getattr(run, "data", None), "params", {}) or {}
        params = dict(run_params)
        model_sha = model_sha or str(params.get("model_sha256", "")).upper()
        if threshold is None:
            threshold = params.get("threshold") or tags.get("threshold")
    if model_sha != EXPECTED_RF_SHA256:
        raise ValueError(
            "La version MLflow ne correspond pas au Random Forest gelé v1-freeze.\n"
            f"  SHA-256 version  : {model_sha or 'absent'}\n"
            f"  SHA-256 attendu  : {EXPECTED_RF_SHA256}"
        )
    if threshold is None:
        raise ValueError(
            f"Seuil absent des tags/paramètres de la version MLflow {version.version}."
        )
    model_uri = f"models:/{model_name}@{alias}"
    clf = mlflow.sklearn.load_model(model_uri)
    return _validate_frozen_model(
        clf=clf,
        threshold=threshold,
        feature_names=FEATURE_NAMES,
        sha256=model_sha,
        path=Path(model_uri),
        source="mlflow",
        model_version=str(getattr(version, "version", "")) or None,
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


def feedback_log_path() -> Path | None:
    """Chemin du journal des labels terrain ; ``FEEDBACK_LOG_PATH=""`` désactive."""
    raw = os.environ.get("FEEDBACK_LOG_PATH")
    if raw is None:
        return DEFAULT_FEEDBACK_LOG_PATH
    raw = raw.strip()
    if not raw:
        return None
    return Path(raw)


def write_feedback_log(record: dict[str, Any], path: Path | None = None) -> None:
    """Ajoute un label terrain au journal JSONL ; ne casse jamais /feedback."""
    target = feedback_log_path() if path is None else path
    if target is None:
        return
    try:
        line = json.dumps(record, ensure_ascii=False)
        with _LOG_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError as exc:
        logger.warning("Écriture du feedback impossible (%s) : %s", target, exc)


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


class PredictBatchRequest(BaseModel):
    """Lot de requêtes d'analyse (1 à 256 éléments)."""

    items: list[PredictRequest] = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Liste de requêtes, chacune au format de /predict.",
    )


class PredictBatchResponse(BaseModel):
    n: int = Field(description="Nombre de requêtes analysées.")
    results: list[PredictResponse] = Field(description="Résultats dans l'ordre du lot.")


class FeedbackRequest(BaseModel):
    """Label terrain associé à une prédiction (boucle de feedback)."""

    request_id: str = Field(
        ..., min_length=1, max_length=128, description="request_id du log de prédiction."
    )
    true_label: int = Field(..., ge=0, le=1, description="0 = normal, 1 = injection.")


class FeedbackResponse(BaseModel):
    status: str
    request_id: str
    true_label: int


class HealthResponse(BaseModel):
    status: str
    model: str
    freeze_tag: str
    model_sha256: str
    threshold: float
    n_features: int
    model_source: str = "file"
    model_version: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    source = (os.environ.get("MODEL_SOURCE", "file").strip().lower() or "file")
    if source not in MODEL_SOURCES:
        raise ValueError(
            f"MODEL_SOURCE invalide : {source!r} (attendu : {', '.join(MODEL_SOURCES)})."
        )
    frozen: FrozenModel | None = None
    registry_error: Exception | None = None
    if source in ("mlflow", "registry", "auto"):
        try:
            frozen = load_frozen_model_from_registry(
                model_name=os.environ.get("MLFLOW_MODEL_NAME", REGISTERED_MODEL_NAME),
                alias=os.environ.get("MLFLOW_MODEL_ALIAS", MODEL_ALIAS),
                tracking_uri=os.environ.get("MLFLOW_TRACKING_URI") or None,
            )
            logger.info(
                "Modèle gelé chargé depuis MLflow (version %s).", frozen.model_version
            )
        except Exception as exc:  # fallback fichier ci-dessous
            registry_error = exc
            logger.warning("Chargement MLflow impossible (%s) : fallback fichier.", exc)
    if frozen is None:
        try:
            frozen = load_frozen_model(model_path)
        except Exception as file_exc:
            if registry_error is not None:
                raise RuntimeError(
                    "Chargement du modèle gelé impossible. "
                    f"Registre MLflow : {registry_error} ; fichier : {file_exc}"
                ) from file_exc
            raise
    app.state.frozen = frozen
    MODEL_INFO.labels(
        model=REGISTERED_MODEL_NAME,
        freeze_tag=FREEZE_TAG,
        model_source=frozen.source,
        model_version=frozen.model_version or "none",
        model_sha256=frozen.sha256,
    ).set(1)
    MODEL_THRESHOLD.set(frozen.threshold)
    yield


app = FastAPI(title="Web Attack Detection API", lifespan=lifespan)

_cors_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Expose des métriques HTTP Prometheus sans compter le scrape /metrics."""
    if request.url.path == "/metrics":
        return await call_next(request)
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path_label = getattr(route, "path", None) or request.url.path
        if path_label not in (
            "/health",
            "/predict",
            "/predict/batch",
            "/feedback",
            "/metrics",
        ):
            path_label = "other"
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method, path=path_label, status=str(status_code)
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(
            method=request.method, path=path_label
        ).observe(time.perf_counter() - started)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Limitation de débit simple (en mémoire) si RATE_LIMIT_PER_MINUTE est défini."""
    raw = os.environ.get("RATE_LIMIT_PER_MINUTE", "").strip()
    if raw and request.url.path in ("/predict", "/predict/batch", "/feedback"):
        try:
            limit = int(raw)
        except ValueError:
            limit = 0
        if limit > 0:
            client = request.client.host if request.client else "unknown"
            now = time.monotonic()
            with _RATE_LOCK:
                bucket = _rate_buckets[client]
                while bucket and now - bucket[0] > 60.0:
                    bucket.popleft()
                if len(bucket) >= limit:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Trop de requêtes : réessayer dans une minute."},
                    )
                bucket.append(now)
    return await call_next(request)


def check_api_key(request: Request) -> None:
    """Si API_KEY est défini, exige l'en-tête X-API-Key sur /predict et /predict/batch."""
    expected = os.environ.get("API_KEY", "")
    if expected and request.headers.get("X-API-Key") != expected:
        raise HTTPException(status_code=401, detail="Clé API absente ou invalide.")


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
        model_source=frozen.source,
        model_version=frozen.model_version,
    )


def _predict_one(
    frozen: FrozenModel,
    req: PredictRequest,
    batch_index: int | None = None,
) -> PredictResponse:
    started = time.perf_counter()
    if req.text is not None:
        input_mode = "text"
        normalized = req.text
    else:
        input_mode = "raw"
        normalized = normalize_request(req.method, req.url, req.body)
    label, score = score_text(frozen, normalized)
    latency_ms = (time.perf_counter() - started) * 1000.0
    tokens = normalized.split()
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": uuid.uuid4().hex,
        "model": REGISTERED_MODEL_NAME,
        "model_sha256": frozen.sha256,
        "model_source": frozen.source,
        "model_version": frozen.model_version,
        "threshold": frozen.threshold,
        "label": label,
        "score": round(score, 6),
        "latency_ms": round(latency_ms, 3),
        "input_mode": input_mode,
        "method": tokens[0] if tokens else "",
        "text_length": len(normalized),
        "text_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
    }
    if batch_index is not None:
        record["batch_index"] = batch_index
    write_prediction_log(record)
    PREDICTIONS_TOTAL.labels(label=str(label), model_source=frozen.source).inc()
    PREDICTION_SCORE.observe(score)
    PREDICTION_LATENCY_SECONDS.observe(latency_ms / 1000.0)
    return PredictResponse(
        label=label,
        score=round(score, 6),
        threshold=frozen.threshold,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    check_api_key(request)
    return _predict_one(request.app.state.frozen, req)


@app.post("/predict/batch", response_model=PredictBatchResponse)
def predict_batch(req: PredictBatchRequest, request: Request) -> PredictBatchResponse:
    check_api_key(request)
    frozen: FrozenModel = request.app.state.frozen
    results = [
        _predict_one(frozen, item, batch_index=index)
        for index, item in enumerate(req.items)
    ]
    return PredictBatchResponse(n=len(results), results=results)


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest, request: Request) -> FeedbackResponse:
    """Enregistre un label terrain pour une prédiction déjà journalisée."""
    check_api_key(request)
    write_feedback_log(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": req.request_id,
            "true_label": req.true_label,
        }
    )
    FEEDBACK_TOTAL.labels(true_label=str(req.true_label)).inc()
    return FeedbackResponse(
        status="recorded",
        request_id=req.request_id,
        true_label=req.true_label,
    )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Endpoint de scrape Prometheus (métriques process, API et modèle)."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
