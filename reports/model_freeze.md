# Gel des modèles (model freeze)

Projet : Machine Learning for Web Attack Detection (OWASP A05:2025 - Injection), Groupe 2.
Date du gel : 19/12/2026
Commit du gel : `<HASH_COMMIT>` (à remplir après `git commit`)
Tag : `v1-freeze`

**Règle.** À partir de ce gel, plus aucun modèle, seuil ni prétraitement n'est modifié. Le jeu `test_v1` est évalué **une seule fois**, après ce gel, avec la même procédure pour les trois modèles. Les seuils ont été choisis sur la validation CSIC uniquement.

## 1. Données

| Fichier | Rôle | SHA-256 |
|---|---|---|
| `data/processed/train.csv` | entraînement (10 676 lignes) | `C7F2EAC2FB08EA1AAC61CDD3C52E8395319C9C12D15B8722F8F1DFDEACA479E7` |
| `data/processed/val.csv` | validation (2 669 lignes), réglage du seuil | `CE4ED7E77252B6FA2A4C62076EE486124A06399D36B275DBE6D8CC00EA6EB5B7` |
| `data/juiceshop_lab/test_v1.csv` | test final Juice Shop, jamais utilisé pour l'entraînement ni le réglage | `E3D6B3B075A5F24693D0164BDDAEF1938E1B8A94A1DEAB451C55EDE6450EC3B9` |

## 2. Modèles gelés

| Modèle | Fichier | SHA-256 | Seuil |
|---|---|---|---|
| Logistic Regression (TF-IDF char n-grams) | `models/logreg_baseline.joblib` | `84CAE282621D61062EDC2ABBE9DDEDCA37D8537FFCC21158205BA36E3842D96B` | 0,5014 |
| Random Forest (features manuelles) | `models/random_forest.joblib` | `BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17` | 0,592 |
| DistilBERT (fine-tuné, mode full, 3 époques, max_len 256) | `models/distilbert/model.safetensors` | `F60CBC0AF3EAF37CC42B61A424E9A6D5D4350ED002DA3CE9BA54E780A00BE650` | 0,21 |

## 3. Scores de validation CSIC (classe positive = injection)

Validation : 2 669 lignes pour les trois modèles.

| Modèle | Précision | Recall | F1 | Accuracy | Taux de fausses alarmes | ROC-AUC | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|
| Logistic Regression (seuil 0,5014) | 0,9764 | 0,9500 | 0,9630 | 0,9798 | 0,0088 | 0,9979 | 1912 / 17 / 37 / 703 |
| Random Forest (seuil 0,592) | 0,9787 | 0,9946 | 0,9866 | 0,9925 | 0,0083 | 0,9997 | 1913 / 16 / 4 / 736 |
| DistilBERT (seuil 0,21) | 0,9973 | 1,0000 | 0,9987 | 0,9993 | non relevé | 1,0000 | 1927 / 2 / 0 / 740 (*) |

(*) Matrice de DistilBERT déduite de la précision, du recall et de n_val ; à confirmer avec `val_predictions.csv`.

Ces scores serviront uniquement à mesurer l'écart de domaine (hypothèse H1). Ils ne désignent pas le meilleur modèle.

## 4. Environnement

- Python : `<à compléter>`
- scikit-learn / numpy : `<à compléter>` (`python -c "import sklearn, numpy; print(sklearn.__version__, numpy.__version__)"`)
- Dépendances : `requirements.txt` au commit du gel.

## 5. Points ouverts et transparence

- Le seuil RF d'un coéquipier (0,702) différait de celui obtenu ici (0,592). Cause non élucidée : à documenter dans le rapport.
- Le fichier `random_forest.joblib` change d'empreinte à chaque sauvegarde ; l'empreinte ci-dessus est celle du fichier gelé. Ne plus relancer `src.models.random_forest`.
- Une première exécution sur `test_v1` a eu lieu avant le gel, avec une version antérieure du Random Forest. Ses résultats ne sont pas retenus et ne sont pas utilisés pour choisir un modèle ou un seuil.
- Le dossier DistilBERT du Drive (`distilbert_sqli_full`) n'a pas été comparé par empreinte au fichier local ci-dessus.
- `models/logreg_baseline.joblib` est versionné dans Git, contrairement à la règle d'équipe n°4.

## 6. Étapes suivantes

1. Commit et tag du gel : `git add reports/model_freeze.md` puis `git commit` puis `git tag v1-freeze`.
2. Évaluation finale unique sur `test_v1`, résultats enregistrés dans `reports/`.
3. Analyse d'erreurs, rapport final, puis PR `develop` vers `main`.
