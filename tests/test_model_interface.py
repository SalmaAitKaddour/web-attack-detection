"""Vérifie que chaque modèle respecte l'interface commune predict_proba."""
from src.models.base import TextClassifier, check_interface, predict
from src.models.baseline_logreg import LogRegDetector
from src.models.random_forest import RandomForestDetector

TEXTS = [
    "get /a?id=1' or 1=1--", "get /index.jsp", "post /login email=admin'--&password=x",
    "get /rest/products/search?q=orange", "get /a?q=<script>alert(1)</script>", "get /b?x=1",
]
LABELS = [1, 0, 1, 0, 1, 0]


def test_logreg_respecte_interface():
    model = LogRegDetector().fit(TEXTS, LABELS)
    assert isinstance(model, TextClassifier)
    check_interface(model, TEXTS)
    assert set(predict(model, TEXTS)) <= {0, 1}


def test_random_forest_respecte_interface():
    model = RandomForestDetector(n_estimators=10, n_jobs=1).fit(TEXTS, LABELS)
    assert isinstance(model, TextClassifier)
    check_interface(model, TEXTS)
    assert set(predict(model, TEXTS)) <= {0, 1}


# DistilBERT (Issam) : ajouter ici le même test quand le prédicteur
# `src/inference/distilbert_predictor.py` exposera predict_proba(textes).



