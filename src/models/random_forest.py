"""random_forest.py - Random Forest sur features handcrafted (M5).

Pipeline :
  1. lit ``data/processed/train.csv`` et ``val.csv`` (colonnes ``text`` et ``label``) ;
  2. extrait les features avec ``src.features.handcrafted.extract_features`` ;
  3. entraîne un ``RandomForestClassifier`` sur le train uniquement ;
  4. évalue sur la validation CSIC aux seuils 0,5 et optimisé (``best_threshold``) ;
  5. sauvegarde le modèle + le seuil + les noms de features dans
     ``models/random_forest.joblib``, les métriques et la figure dans ``reports/`` ;
  6. évalue une seule fois sur le jeu gelé ``data/juiceshop_lab/test_v1.csv``
     avec le seuil choisi sur la validation (évaluation finale, aucun réglage).

Le jeu Juice Shop n'est jamais utilisé pour entraîner ni pour choisir le seuil.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.evaluation.metrics import (
    best_threshold,
    compute_metrics,
    format_report,
    plot_confusion_matrix,
    save_metrics,
)
from src.features.handcrafted import FEATURE_NAMES, extract_features
from src.preprocessing.build_csic import OUT_DIR, REPORT_DIR, ROOT
from src.preprocessing.normalize import normalize_request

# --- Paramètres reproductibles -------------------------------------------------
SEED = 42
N_ESTIMATORS = 500
MAX_DEPTH = None
MIN_SAMPLES_LEAF = 2
MIN_SAMPLES_SPLIT = 2
MAX_FEATURES = "sqrt"

MODEL_PATH = ROOT / "models" / "random_forest.joblib"
TEST_CSV = ROOT / "data" / "juiceshop_lab" / "test_v1.csv"


class RandomForestDetector:
    """Enchaîne : features handcrafted -> RandomForestClassifier -> probabilité d'injection."""

    def __init__(
        self,
        n_estimators: int = N_ESTIMATORS,
        max_depth: int | None = MAX_DEPTH,
        min_samples_leaf: int = MIN_SAMPLES_LEAF,
        min_samples_split: int = MIN_SAMPLES_SPLIT,
        max_features: str = MAX_FEATURES,
        class_weight: str | None = "balanced",
        random_state: int = SEED,
        n_jobs: int = -1,
        feature_extractor=None,
    ):
        self.feature_extractor = feature_extractor or extract_features
        self.feature_names_ = list(FEATURE_NAMES) if feature_extractor is None else None
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_features=max_features,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self._fitted = False

    def _features(self, texts) -> np.ndarray:
        X = np.asarray(self.feature_extractor(texts), dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Le modèle n'est pas entraîné : appelle d'abord fit().")

    def fit(self, texts, y) -> "RandomForestDetector":
        """Entraîne le modèle sur des textes normalisés et leurs labels (0/1)."""
        X = self._features(texts)
        y = np.asarray(y).astype(int).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X a {X.shape[0]} lignes mais y en a {y.shape[0]}.")
        self.clf.fit(X, y)
        if self.feature_names_ is None:
            self.feature_names_ = [f"feature_{i}" for i in range(X.shape[1])]
        self._fitted = True
        return self

    def transform(self, texts) -> np.ndarray:
        """Retourne la matrice de features utilisée par le modèle."""
        return self._features(texts)

    def predict_proba(self, texts) -> np.ndarray:
        """Probabilité que chaque requête soit une injection (classe 1)."""
        self._check_fitted()
        return self.clf.predict_proba(self._features(texts))[:, 1]

    def predict(self, texts, threshold: float = 0.5) -> np.ndarray:
        """Étiquette 1 si probabilité >= threshold, sinon 0."""
        return (self.predict_proba(texts) >= float(threshold)).astype(int)

    def feature_importances(self) -> list[tuple[str, float]]:
        """Importances des features, triées de la plus forte à la plus faible."""
        self._check_fitted()
        pairs = zip(self.feature_names_, self.clf.feature_importances_)
        return sorted(((str(n), float(v)) for n, v in pairs), key=lambda kv: kv[1], reverse=True)

    def save(self, path: Path = MODEL_PATH, threshold: float = 0.5) -> Path:
        """Sérialise le classifieur, le seuil figé et l'ordre des features avec joblib."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "clf": self.clf,
            "threshold": float(threshold),
            "feature_names": list(self.feature_names_),
        }
        joblib.dump(artifact, path)
        return path


def load_artifact(path: Path = MODEL_PATH) -> dict:
    """Recharge un artefact sauvegardé par ``RandomForestDetector.save``.

    On ne sérialise pas la classe ``RandomForestDetector`` elle-même (cela pose
    problème quand le script est lancé avec ``python -m`` : la classe est alors
    enregistrée sous ``__main__``). On recharge uniquement le classifieur
    scikit-learn et on reconstruit l'enveloppe autour de ``extract_features``.
    """
    payload = joblib.load(path)
    detector = RandomForestDetector(feature_extractor=extract_features)
    detector.clf = payload["clf"]
    detector.feature_names_ = list(payload.get("feature_names", FEATURE_NAMES))
    detector._fitted = True
    return {
        "model": detector,
        "threshold": float(payload["threshold"]),
        "feature_names": detector.feature_names_,
    }


def build_juiceshop_texts(df: pd.DataFrame) -> list[str]:
    """Reconstruit le texte normalisé d'une ligne de ``test_v1.csv``.

    ``test_v1.csv`` contient ``method``, ``path``, ``params`` et ``body`` séparés.
    On reforme l'URL ``path?params`` puis on applique la MÊME normalisation que
    pour CSIC (``normalize_request``).
    """
    texts: list[str] = []
    for method, path, params, body in zip(
        df["method"], df["path"], df["params"], df["body"]
    ):
        path_s = "" if pd.isna(path) else str(path)
        params_s = "" if pd.isna(params) else str(params)
        url = f"{path_s}?{params_s}" if params_s else path_s
        texts.append(normalize_request(method, url, body))
    return texts


def evaluate_juiceshop(
    model: RandomForestDetector,
    threshold: float,
    test_csv: Path = TEST_CSV,
    report_path: Path = REPORT_DIR / "rf_juiceshop_metrics.json",
    figure_path: Path = REPORT_DIR / "figures" / "rf_juiceshop_confusion.png",
) -> dict:
    """Évaluation finale sur Juice Shop avec le seuil figé issu de la validation."""
    df = pd.read_csv(test_csv)
    texts = build_juiceshop_texts(df)
    y_true = df["label"].astype(int).to_numpy()
    scores = model.predict_proba(texts)
    y_pred = (scores >= float(threshold)).astype(int)

    metrics = compute_metrics(y_true, y_pred, scores)
    print(format_report(metrics, f"Random Forest - Juice Shop test_v1 (seuil {threshold:.3f})"))

    out = {**metrics, "threshold": float(threshold), "dataset": "juiceshop_test_v1"}
    save_metrics(out, report_path)
    plot_confusion_matrix(metrics, "Random Forest - Juice Shop (test_v1)", figure_path)
    return out


def save_feature_importances(
    model: RandomForestDetector,
    path: Path = REPORT_DIR / "rf_feature_importances.csv",
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model.feature_importances(), columns=["feature", "importance"]).to_csv(
        path, index=False
    )


def main(test_csv: Path = TEST_CSV, skip_test: bool = False) -> dict:
    """Entraîne le RF, évalue sur validation CSIC puis (option) sur Juice Shop."""
    train = pd.read_csv(OUT_DIR / "train.csv")
    val = pd.read_csv(OUT_DIR / "val.csv")

    model = RandomForestDetector().fit(train["text"], train["label"])

    # 1) Validation CSIC au seuil par défaut 0,5
    val_score = model.predict_proba(val["text"])
    m_default = compute_metrics(
        val["label"], (val_score >= 0.5).astype(int), val_score
    )
    print(format_report(m_default, "Random Forest - validation CSIC (seuil 0.5)"))

    # 2) Seuil optimisé sur la validation uniquement
    best = best_threshold(val["label"], val_score)
    m_best = compute_metrics(
        val["label"], (val_score >= best["threshold"]).astype(int), val_score
    )
    print(format_report(m_best, f"Random Forest - validation CSIC (seuil {best['threshold']:.3f})"))

    # 3) Sauvegardes
    model.save(MODEL_PATH, threshold=best["threshold"])
    save_metrics(
        {"threshold_0.5": m_default, "threshold_best": {**m_best, **best}},
        REPORT_DIR / "rf_val_metrics.json",
    )
    plot_confusion_matrix(
        m_best, "Random Forest - validation CSIC", REPORT_DIR / "figures" / "rf_val_confusion.png"
    )
    save_feature_importances(model)

    print("\nTop 10 importances des features :")
    for name, value in model.feature_importances()[:10]:
        print(f"  {name:22s} {value:.4f}")

    results = {"val_threshold_0.5": m_default, "val_threshold_best": {**m_best, **best}}
    if not skip_test:
        results["juiceshop_test_v1"] = evaluate_juiceshop(model, best["threshold"], test_csv)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et évalue le Random Forest (M5).")
    parser.add_argument("--test-csv", default=str(TEST_CSV), help="CSV Juice Shop pour l'évaluation finale.")
    parser.add_argument("--skip-test", action="store_true", help="Ne pas évaluer sur Juice Shop.")
    args = parser.parse_args()
    main(test_csv=Path(args.test_csv), skip_test=args.skip_test)
