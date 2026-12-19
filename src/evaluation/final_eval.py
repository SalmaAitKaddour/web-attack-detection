"""final_eval.py - Évaluation finale UNIQUE des trois modèles gelés sur test_v1.

Deux modes (depuis la racine du dépôt) :

    python -m src.evaluation.final_eval --selftest
        Test à blanc : recharge les 3 modèles et les évalue sur data/processed/val.csv
        (PAS sur test_v1) pour vérifier qu'on retrouve les scores de validation du gel.
        Peut être lancé autant de fois que nécessaire.

    python -m src.evaluation.final_eval
        Évaluation finale sur test_v1. À lancer UNE SEULE FOIS.

Garde-fous du mode final :
  1. le tag Git `v1-freeze` doit exister ;
  2. les empreintes SHA-256 (modèles et données) doivent être celles de reports/model_freeze.md ;
  3. les seuils lus dans les artefacts doivent être ceux du gel ;
  4. un verrou (reports/final_eval.lock) empêche toute seconde exécution.

Aucun seuil n'est réglé ici : ils viennent des artefacts gelés.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("USE_TF", "0")                 # évite de charger TensorFlow (inutile ici)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # réduit les messages TensorFlow

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.evaluation.metrics import (compute_metrics, format_report,
                                    plot_confusion_matrix, save_metrics)
# Import obligatoire au niveau du module : le .joblib de la LogReg référence cette classe.
from src.models.baseline_logreg import LogRegDetector  # noqa: F401
from src.preprocessing.build_test_text import build_url
from src.preprocessing.normalize import normalize_request

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
LOCK = REPORTS / "final_eval.lock"
FREEZE_TAG = "v1-freeze"

TEST_CSV = ROOT / "data" / "juiceshop_lab" / "test_v1.csv"
VAL_CSV = ROOT / "data" / "processed" / "val.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"

# --- Empreintes et seuils du gel (reports/model_freeze.md) -------------------------
SHA = {
    TRAIN_CSV: "C7F2EAC2FB08EA1AAC61CDD3C52E8395319C9C12D15B8722F8F1DFDEACA479E7",
    VAL_CSV: "CE4ED7E77252B6FA2A4C62076EE486124A06399D36B275DBE6D8CC00EA6EB5B7",
    TEST_CSV: "E3D6B3B075A5F24693D0164BDDAEF1938E1B8A94A1DEAB451C55EDE6450EC3B9",
    MODELS / "logreg_baseline.joblib":
        "84CAE282621D61062EDC2ABBE9DDEDCA37D8537FFCC21158205BA36E3842D96B",
    MODELS / "random_forest.joblib":
        "BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17",
    MODELS / "distilbert" / "model.safetensors":
        "F60CBC0AF3EAF37CC42B61A424E9A6D5D4350ED002DA3CE9BA54E780A00BE650",
}
FROZEN_THRESHOLD = {"logreg": 0.5014, "random_forest": 0.592, "distilbert": 0.21}
FROZEN_VAL_F1 = {"logreg": 0.9630, "random_forest": 0.9866, "distilbert": 0.9987}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def check_hashes(paths: list[Path]) -> None:
    for p in paths:
        if not p.exists():
            sys.exit(f"ARRÊT : fichier introuvable : {p}")
        if sha256(p) != SHA[p]:
            sys.exit(f"ARRÊT : l'empreinte de {p.name} diffère de celle du gel.")


def check_final_guards() -> None:
    if LOCK.exists():
        sys.exit("ARRÊT : l'évaluation finale a déjà été lancée (reports/final_eval.lock).")
    tags = subprocess.run(["git", "tag", "--list", FREEZE_TAG], cwd=ROOT,
                          capture_output=True, text=True).stdout.split()
    if FREEZE_TAG not in tags:
        sys.exit(f"ARRÊT : le tag Git {FREEZE_TAG} n'existe pas. Gelez d'abord les modèles.")
    check_hashes(list(SHA))
    print("Garde-fous OK : tag présent, empreintes conformes au gel.")


# --- Chargement des modèles (artefacts du dépôt) -----------------------------------

class DistilBertScorer:
    """Interface commune : predict_proba(textes normalisés) -> P(injection), shape (n,)."""

    def __init__(self, folder: Path, max_len: int, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(folder))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(folder)).eval()
        self.max_len, self.batch_size = max_len, batch_size

    def predict_proba(self, texts) -> np.ndarray:
        texts = [str(t) for t in texts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], truncation=True,
                               max_length=self.max_len, padding=True, return_tensors="pt")
                enc.pop("token_type_ids", None)  # DistilBERT n'en a pas besoin
                logits = self.model(**enc).logits
                out.append(self.torch.softmax(logits, dim=1)[:, 1].numpy())
        return np.concatenate(out)


def load_models() -> dict[str, tuple[object, float]]:
    """Renvoie {nom: (objet avec predict_proba, seuil lu dans l'artefact gelé)}."""
    from src.models.random_forest import load_artifact

    print(f"scikit-learn utilisé pour l'évaluation : {sklearn.__version__}")

    lr = joblib.load(MODELS / "logreg_baseline.joblib")      # {"model", "threshold"}
    # Compatibilité : la LogReg a été sauvegardée avec une version de scikit-learn plus récente
    # (attribut `multi_class` supprimé). Pour une régression binaire, "auto" donne le même
    # calcul (sigmoïde). Le test à blanc (--selftest) vérifie que le F1 est bien retrouvé.
    clf = lr["model"].clf
    if not hasattr(clf, "multi_class"):
        clf.multi_class = "auto"

    rf = load_artifact(MODELS / "random_forest.joblib")      # {"model", "threshold", ...}
    cfg = json.load(open(MODELS / "distilbert" / "inference_config.json"))
    db = DistilBertScorer(MODELS / "distilbert", int(cfg.get("max_len", 256)))

    models = {
        "logreg": (lr["model"], float(lr["threshold"])),
        "random_forest": (rf["model"], float(rf["threshold"])),
        "distilbert": (db, float(cfg["threshold"])),
    }
    for name, (_, thr) in models.items():
        if abs(thr - FROZEN_THRESHOLD[name]) > 1e-3:
            sys.exit(f"ARRÊT : seuil de {name} = {thr}, différent du gel ({FROZEN_THRESHOLD[name]}).")
    return models


# --- Texte des données -------------------------------------------------------------

def texts_from_test(df: pd.DataFrame) -> list[str]:
    """Même construction que src/preprocessing/build_test_text.py (pas d'autres colonnes)."""
    return [normalize_request(m, build_url(p, q), b)
            for m, p, q, b in zip(df["method"], df["path"], df["params"], df["body"])]


# --- Modes -------------------------------------------------------------------------

def run_selftest() -> None:
    """Rejoue la validation CSIC avec les artefacts gelés. N'ouvre PAS test_v1."""
    check_hashes([p for p in SHA if p != TEST_CSV])
    models = load_models()
    val = pd.read_csv(VAL_CSV)
    y = val["label"].astype(int).to_numpy()
    print(f"Test à blanc sur val.csv ({len(val)} lignes)")
    for name, (model, thr) in models.items():
        scores = np.asarray(model.predict_proba(val["text"].astype(str).tolist()))
        pred = (scores >= thr).astype(int)
        m = compute_metrics(y, pred, scores)
        ok = abs(m["f1"] - FROZEN_VAL_F1[name]) < 1e-3
        print(f"{name:14s} seuil={thr:.4f} F1={m['f1']:.4f} (gel {FROZEN_VAL_F1[name]:.4f}) "
              f"TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}  -> {'OK' if ok else 'DIFFÉRENT'}")


def run_final() -> None:
    check_final_guards()
    REPORTS.mkdir(exist_ok=True)
    LOCK.write_text(f"lancé le {datetime.now().isoformat()}\n")  # posé AVANT tout calcul
    print("Verrou posé : cette évaluation ne pourra pas être relancée.")

    models = load_models()
    df = pd.read_csv(TEST_CSV)
    texts = texts_from_test(df)
    y = df["label"].astype(int).to_numpy()
    print(f"test_v1 : {len(df)} lignes, {int(y.sum())} injections")

    results = {}
    per_row = df[[c for c in ("id", "scenario", "label") if c in df.columns]].copy()
    per_row["text"] = texts
    for name, (model, thr) in models.items():
        scores = np.asarray(model.predict_proba(texts))
        pred = (scores >= thr).astype(int)
        m = compute_metrics(y, pred, scores)
        print(format_report(m, f"{name} - Juice Shop test_v1 (seuil {thr:.4f})"))
        results[name] = {**m, "threshold": thr, "dataset": "juiceshop_test_v1"}
        per_row[f"{name}_proba"] = scores
        per_row[f"{name}_pred"] = pred
        plot_confusion_matrix(m, f"{name} - Juice Shop (test_v1)",
                              REPORTS / "figures" / f"final_{name}_confusion.png")

    save_metrics(results, REPORTS / "final_eval_test_v1.json")
    per_row.to_csv(REPORTS / "final_eval_test_v1_predictions.csv", index=False)
    print("Enregistré : reports/final_eval_test_v1.json et ..._predictions.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--selftest", action="store_true",
                    help="test à blanc sur val.csv (n'ouvre pas test_v1)")
    args = ap.parse_args()
    run_selftest() if args.selftest else run_final()
