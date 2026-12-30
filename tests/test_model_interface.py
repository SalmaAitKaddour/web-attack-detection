"""Vérifie que chaque modèle respecte l'interface commune predict_proba."""
from src.models.base import TextClassifier, check_interface, predict
from src.models.baseline_logreg import LogRegDetector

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

# Random Forest (Oussama) et DistilBERT (Issam) : ajouter ici le même test
# quand leur classe expose predict_proba(textes).



