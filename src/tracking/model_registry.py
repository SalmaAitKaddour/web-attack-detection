"""model_registry.py - enregistrement du Random Forest gelé dans MLflow.

Ce script ne réentraîne rien et ne modifie pas le gel ``v1-freeze`` : il
recharge l'artefact gelé (SHA vérifié), le logge au format MLflow Model puis
l'enregistre dans le Model Registry sous ``web-attack-random-forest`` avec
l'alias ``v1-freeze``.

Prérequis d'environnement : le modèle a été sérialisé avec scikit-learn 1.6.1.
Il faut donc l'exécuter dans un environnement compatible (Python 3.11/3.13 +
scikit-learn 1.6.1), pas avec scikit-learn 1.10.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

from src.features.handcrafted import FEATURE_NAMES, extract_features
from src.tracking.mlflow_logging import (
    EXPECTED_RF_SHA256,
    ROOT,
    _init_mlflow,
    sha256_file,
)

REGISTERED_MODEL_NAME = "web-attack-random-forest"
MODEL_ALIAS = "v1-freeze"
FREEZE_TAG = "v1-freeze"


def register_frozen_model(model_path: Path) -> tuple[str, str]:
    """Logge et enregistre le modèle gelé ; retourne (version, run_id)."""
    model_path = Path(model_path)
    model_sha = sha256_file(model_path)
    if model_sha != EXPECTED_RF_SHA256:
        raise ValueError(
            "Le modèle ne correspond pas au Random Forest gelé v1-freeze.\n"
            f"  SHA-256 obtenu  : {model_sha}\n"
            f"  SHA-256 attendu : {EXPECTED_RF_SHA256}"
        )

    with warnings.catch_warnings():
        # Le modèle gelé vient de scikit-learn 1.6.1 ; on charge dans le même
        # environnement, donc pas d'avertissement de version.
        warnings.simplefilter("ignore")
        try:
            payload = joblib.load(model_path)
        except TypeError as exc:
            raise RuntimeError(
                "Chargement impossible : ce modèle a été sérialisé avec "
                "scikit-learn 1.6.1. Lance ce script dans un environnement "
                "Python 3.11 + scikit-learn 1.6.1 (pas scikit-learn 1.10)."
            ) from exc
    clf = payload["clf"]
    threshold = float(payload["threshold"])
    input_example = extract_features(
        ["get /rest/products/search?q=orange", "get /x?id=1' or 1=1--"]
    )[:1]

    _init_mlflow()
    with mlflow.start_run(run_name="register_rf_v1_freeze") as run:
        mlflow.set_tags(
            {
                "author": "Oussama",
                "model": "random_forest",
                "stage": "registry",
                "freeze_tag": FREEZE_TAG,
                "model_sha256": model_sha,
            }
        )
        mlflow.log_params(
            {
                "threshold": threshold,
                "n_features": len(FEATURE_NAMES),
                "feature_set": "handcrafted_39",
                "n_estimators": int(getattr(clf, "n_estimators", 0)),
                "random_state": int(getattr(clf, "random_state", -1) or -1),
                "model_sha256": model_sha,
            }
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=clf,
            name="model",
            # MLflow 3 utilise skops par défaut ; il refuse le type interne
            # sklearn.tree._tree.Tree d'un Random Forest sans liste de confiance.
            serialization_format="pickle",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=input_example,
            pip_requirements=[
                "scikit-learn==1.6.1",
                "numpy==2.2.4",
                "pandas==2.2.3",
                "joblib==1.4.2",
            ],
            metadata={"freeze_tag": FREEZE_TAG, "model_sha256": model_sha},
        )

    version = str(model_info.registered_model_version)
    client = MlflowClient()
    client.update_registered_model(
        name=REGISTERED_MODEL_NAME,
        description=(
            "Random Forest handcrafted (39 features) gelé v1-freeze. "
            f"Seuil {threshold:.4f}, SHA-256 {model_sha}."
        ),
    )
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS, version)
    for key, value in {
        "freeze_tag": FREEZE_TAG,
        "model_sha256": model_sha,
        "threshold": str(threshold),
        "dataset_val": "csic_val",
    }.items():
        client.set_model_version_tag(REGISTERED_MODEL_NAME, version, key, value)

    return version, run.info.run_id


def main(model_path: Path = ROOT / "models" / "random_forest.joblib") -> None:
    version, run_id = register_frozen_model(Path(model_path))
    print(f"Modèle enregistré : {REGISTERED_MODEL_NAME}")
    print(f"Version           : {version}")
    print(f"Alias             : {MODEL_ALIAS}")
    print(f"Run MLflow        : {run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enregistre le Random Forest gelé dans le MLflow Model Registry."
    )
    parser.add_argument(
        "--model-path",
        default=str(ROOT / "models" / "random_forest.joblib"),
        help="Chemin du random_forest.joblib gelé (v1-freeze).",
    )
    args = parser.parse_args()
    main(model_path=Path(args.model_path))
