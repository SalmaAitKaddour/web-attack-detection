"""
base.py - Interface COMMUNE des modèles (LogReg, Random Forest, DistilBERT).

Règle unique pour toute l'équipe :

    model.predict_proba(textes) -> np.ndarray de forme (n,), floats dans [0, 1]
                                   = probabilité que la requête soit une INJECTION

 - `textes` : liste / Series / array de str DÉJÀ normalisés (normalize_request).
   Le modèle ne normalise pas lui-même : le prétraitement est fait en amont.
 - une seule colonne (classe 1), pas la matrice (n, 2) de scikit-learn.
 - le seuil de décision n'est PAS dans predict_proba (voir `predict`).

Avantage : metrics.py, le notebook d'évaluation, l'API et tail_and_score.py appellent
tous les modèles de la même façon.
"""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class TextClassifier(Protocol):
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Probabilité d'injection pour chaque texte, shape (n,)."""
        ...


def predict(model: TextClassifier, texts: Sequence[str], threshold: float = 0.5) -> np.ndarray:
    """Étiquettes 0/1 à partir de predict_proba et d'un seuil."""
    return (model.predict_proba(texts) >= threshold).astype(int)


def check_interface(model: TextClassifier, texts: Sequence[str]) -> np.ndarray:
    """Vérifie le contrat (shape, bornes). À utiliser dans les tests de chaque modèle."""
    p = np.asarray(model.predict_proba(texts))
    assert p.shape == (len(texts),), f"shape {p.shape}, attendu ({len(texts)},)"
    assert np.all((p >= 0) & (p <= 1)), "probabilités hors de [0, 1]"
    return p
