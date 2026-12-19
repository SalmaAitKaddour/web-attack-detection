"""mlflow_logging.py - enregistrement des runs Random Forest dans MLflow.

Le gel ``v1-freeze`` interdit de réentraîner les modèles ou de relancer
l'évaluation finale. Ce script ne fait donc AUCUN entraînement et AUCUNE
prédiction : il lit les rapports déjà produits dans ``reports/`` et les
enregistre dans MLflow (expérience ``web-attack-detection``, stockage local
``mlruns/`` ignoré par Git).

Deux runs séparés sont créés :

1. ``rf_v1_handcrafted`` : validation CSIC (params + métriques + artefacts) ;
2. ``final_eval_juiceshop_rf_v1`` : évaluation finale sur Juice Shop
   (tag ``final_evaluation=true``, seuil figé issu de la validation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlflow

from src.features.handcrafted import FEATURE_NAMES
from src.models import random_forest as rf

ROOT = Path(__file__).resolve().parents[2]
TRACKING_DIR = ROOT / "mlruns"
TRACKING_DB = TRACKING_DIR / "mlflow.db"
TRACKING_URI = f"sqlite:///{TRACKING_DB}"
EXPERIMENT_NAME = "web-attack-detection"
FREEZE_TAG = "v1-freeze"
# Empreinte du modèle Random Forest gelé (voir reports/model_freeze.md).
EXPECTED_RF_SHA256 = "BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _init_mlflow() -> None:
    """Configure le stockage local SQLite et l'expérience (créée si nécessaire)."""
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def _log_artifact(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Artefact introuvable : {path}")
    mlflow.log_artifact(str(path))


def log_validation_run(model_path: Path) -> str:
    """Run de développement : validation CSIC du RF handcrafted."""
    metrics_path = ROOT / "reports" / "rf_val_metrics.json"
    with open(metrics_path, encoding="utf-8") as f:
        report = json.load(f)
    m = report["threshold_best"]

    model_sha = sha256_file(model_path)
    if model_sha != EXPECTED_RF_SHA256:
        raise ValueError(
            "Le modèle fourni ne correspond pas au modèle gelé v1-freeze.\n"
            f"  SHA-256 obtenu  : {model_sha}\n"
            f"  SHA-256 attendu : {EXPECTED_RF_SHA256}\n"
            "Utilise --model-path pour pointer vers l'artefact gelé."
        )

    with mlflow.start_run(run_name="rf_v1_handcrafted") as run:
        mlflow.set_tags(
            {
                "author": "Oussama",
                "model": "random_forest",
                "feature_set": "handcrafted",
                "dataset_eval": "csic_val",
                "stage": "development",
                "freeze_tag": FREEZE_TAG,
            }
        )
        mlflow.log_params(
            {
                "n_estimators": rf.N_ESTIMATORS,
                "max_depth": str(rf.MAX_DEPTH),
                "min_samples_leaf": rf.MIN_SAMPLES_LEAF,
                "min_samples_split": rf.MIN_SAMPLES_SPLIT,
                "max_features": rf.MAX_FEATURES,
                "class_weight": "balanced",
                "random_state": rf.SEED,
                "n_features": len(FEATURE_NAMES),
                "feature_set": "handcrafted_39",
            }
        )
        mlflow.log_metrics(
            {
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "val_f1": m["f1"],
                "val_accuracy": m["accuracy"],
                "val_fpr": m["false_positive_rate"],
                "val_roc_auc": m["roc_auc"],
                "val_tn": m["tn"],
                "val_fp": m["fp"],
                "val_fn": m["fn"],
                "val_tp": m["tp"],
                "val_threshold_best": m["threshold"],
            }
        )
        mlflow.set_tag("model_sha256", model_sha)
        _log_artifact(model_path)
        _log_artifact(metrics_path)
        _log_artifact(ROOT / "reports" / "figures" / "rf_val_confusion.png")
        _log_artifact(ROOT / "reports" / "rf_feature_importances.csv")
        return run.info.run_id


def log_final_eval_run() -> str:
    """Run final séparé : évaluation Juice Shop avec le seuil figé."""
    final_json = ROOT / "reports" / "final_eval_test_v1.json"
    with open(final_json, encoding="utf-8") as f:
        final_report = json.load(f)
    m = final_report["random_forest"]

    with mlflow.start_run(run_name="final_eval_juiceshop_rf_v1") as run:
        mlflow.set_tags(
            {
                "author": "Oussama",
                "model": "random_forest",
                "dataset_eval": "juiceshop_test_v1",
                "stage": "final",
                "final_evaluation": "true",
                "threshold_source": "csic_val",
                "freeze_tag": FREEZE_TAG,
            }
        )
        mlflow.log_params(
            {
                "threshold": m["threshold"],
                "model": "random_forest",
                "dataset": m["dataset"],
                "n": m["n"],
            }
        )
        mlflow.log_metrics(
            {
                "test_precision": m["precision"],
                "test_recall": m["recall"],
                "test_f1": m["f1"],
                "test_accuracy": m["accuracy"],
                "test_fpr": m["false_positive_rate"],
                "test_roc_auc": m["roc_auc"],
                "test_tn": m["tn"],
                "test_fp": m["fp"],
                "test_fn": m["fn"],
                "test_tp": m["tp"],
            }
        )
        mlflow.set_tag("model_sha256", EXPECTED_RF_SHA256)
        _log_artifact(final_json)
        _log_artifact(ROOT / "reports" / "figures" / "final_random_forest_confusion.png")
        _log_artifact(ROOT / "reports" / "model_freeze.md")
        return run.info.run_id


def main(model_path: Path = ROOT / "models" / "random_forest.joblib") -> None:
    _init_mlflow()
    run_val = log_validation_run(Path(model_path))
    print(f"Run validation CSIC : {run_val}")
    run_final = log_final_eval_run()
    print(f"Run final Juice Shop: {run_final}")
    print(f"MLflow tracking URI : {TRACKING_URI}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enregistre les runs Random Forest dans MLflow sans réentraîner."
    )
    parser.add_argument(
        "--model-path",
        default=str(ROOT / "models" / "random_forest.joblib"),
        help="Chemin du random_forest.joblib gelé (v1-freeze).",
    )
    args = parser.parse_args()
    main(model_path=Path(args.model_path))
