# Gel des modèles (model freeze)

Projet : Machine Learning for Web Attack Detection (OWASP A05:2025 - Injection), Groupe 2.
Date du gel : 19/12/2026
Tag : `v1-freeze` (le commit du tag contient ce fichier et `src/evaluation/final_eval.py`)

**Règle.** À partir de ce gel, plus aucun modèle, seuil ni prétraitement n'est modifié. Le jeu `test_v1` est évalué **une seule fois**, après ce gel, avec la même procédure pour les trois modèles. Les seuils ont été choisis sur la validation CSIC uniquement.

## 1. Données

| Fichier | Rôle | SHA-256 |
|---|---|---|
| `data/processed/train.csv` | entraînement (10 676 lignes) | `C7F2EAC2FB08EA1AAC61CDD3C52E8395319C9C12D15B8722F8F1DFDEACA479E7` |
| `data/processed/val.csv` | validation (2 669 lignes), réglage du seuil | `CE4ED7E77252B6FA2A4C62076EE486124A06399D36B275DBE6D8CC00EA6EB5B7` |
| `data/juiceshop_lab/test_v1.csv` | test final Juice Shop, jamais utilisé pour l'entraînement ni le réglage | `E3D6B3B075A5F24693D0164BDDAEF1938E1B8A94A1DEAB451C55EDE6450EC3B9` |

Texte de `test_v1` : construit comme dans `src/preprocessing/build_test_text.py` (`method`, `path`, `params`, `body` puis `normalize_request`), comme pour CSIC.

## 2. Modèles gelés

| Modèle | Fichier | SHA-256 | Seuil (lu dans l'artefact) |
|---|---|---|---|
| Logistic Regression (TF-IDF char n-grams + features manuelles) | `models/logreg_baseline.joblib` | `84CAE282621D61062EDC2ABBE9DDEDCA37D8537FFCC21158205BA36E3842D96B` | 0,5009 |
| Random Forest (features manuelles) | `models/random_forest.joblib` | `BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17` | 0,5921 |
| DistilBERT (fine-tuné, mode full, 3 époques, max_len 256) | `models/distilbert/model.safetensors` | `F60CBC0AF3EAF37CC42B61A424E9A6D5D4350ED002DA3CE9BA54E780A00BE650` | 0,21 |

## 3. Scores de validation CSIC (classe positive = injection)

Validation : 2 669 lignes pour les trois modèles. Valeurs obtenues en rechargeant les artefacts gelés (`python -m src.evaluation.final_eval --selftest`, qui n'ouvre pas `test_v1`).

| Modèle | Précision | Recall | F1 | TN / FP / FN / TP |
|---|---|---|---|---|
| Logistic Regression (seuil 0,5009) | 0,9764 | 0,9500 | 0,9630 | 1912 / 17 / 37 / 703 |
| Random Forest (seuil 0,5921) | 0,9787 | 0,9946 | 0,9866 | 1913 / 16 / 4 / 736 |
| DistilBERT (seuil 0,21) | 0,9973 | 1,0000 | 0,9987 | 1927 / 2 / 0 / 740 |

Autres métriques : voir `reports/logreg_val_metrics.json`, `reports/rf_val_metrics.json` et `reports/distilbert/`.

Ces scores serviront uniquement à mesurer l'écart de domaine (hypothèse H1). Ils ne désignent pas le meilleur modèle.

## 4. Environnement

- Python 3.11 ; scikit-learn 1.6.1 (poste d'évaluation) ; numpy et versions exactes : voir `requirements.txt` au commit du tag.
- La LogReg a été sauvegardée avec scikit-learn 1.10.0 et est rechargée avec 1.6.1 (avertissements `InconsistentVersionWarning`). L'attribut `multi_class`, absent de l'artefact, est fixé à `"auto"` au chargement (régression binaire : même calcul). L'équivalence est confirmée par le test à blanc : mêmes F1 et mêmes matrices de confusion que sur la validation du gel.

## 5. Points ouverts et transparence

- Seuil de la LogReg : `reports/logreg_val_metrics.json` indique 0,5014, l'artefact 0,5009. Résultats identiques sur la validation ; le seuil de l'artefact (0,5009) est celui utilisé.
- Le seuil RF d'un coéquipier (0,702) différait de celui obtenu ici (0,592). Cause non élucidée : à documenter dans le rapport.
- `random_forest.joblib` change d'empreinte à chaque sauvegarde ; l'empreinte ci-dessus est celle du fichier gelé. Ne plus lancer `python -m src.models.random_forest` (son `main()` évalue `test_v1` sauf avec `--skip-test`).
- Une première exécution sur `test_v1` a eu lieu avant le gel, avec une version antérieure du Random Forest. Ses résultats ne sont pas retenus et ne sont pas utilisés pour choisir un modèle ou un seuil.
- Le fichier LogReg référence la classe `LogRegDetector` enregistrée sous `__main__` ; `final_eval.py` l'importe explicitement pour le recharger.
- Le dossier DistilBERT du Drive (`distilbert_sqli_full`) n'a pas été comparé par empreinte au fichier local ci-dessus.
- `models/logreg_baseline.joblib` est versionné dans Git, contrairement à la règle d'équipe n°4.

- Historique du tag : un premier commit de gel (8024efa, 19/12/2026 15:23, uniquement model_freeze.md) a été remplacé par le commit du tag actuel, après correction du seuil de la LogReg (0,5009), ajout de la section Environnement et de final_eval.py. Aucun résultat sur test_v1 n'avait été produit entre les deux.

## 6. Étapes suivantes

1. Commit de ce fichier et de `src/evaluation/final_eval.py`, puis tag `v1-freeze`.
2. Évaluation finale unique : `python -m src.evaluation.final_eval` (résultats dans `reports/final_eval_test_v1.json` et `reports/final_eval_test_v1_predictions.csv`).
3. Analyse d'erreurs, rapport final, puis PR `develop` vers `main`.
