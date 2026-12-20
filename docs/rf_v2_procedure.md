# Procédure Random Forest v2 (sans casser le gel `v1-freeze`)

Cette procédure décrit comment préparer un nouveau Random Forest **candidat** puis,
si les résultats sont validés, créer un nouveau gel `v2-freeze`, sans jamais
modifier les artefacts, seuils ou données du gel `v1-freeze`.

## 1. Règles

- Ne pas supprimer ni déplacer le tag `v1-freeze`.
- Ne jamais écraser `models/random_forest.joblib`, `data/processed/train.csv`,
  `data/processed/val.csv` ni `data/juiceshop_lab/test_v1.csv` en place.
- Choisir les hyperparamètres et le seuil **uniquement sur la validation CSIC**.
- `test_v1` a déjà été utilisé pour l'évaluation finale v1 : pour un modèle v2,
  prévoir un nouveau jeu de test gelé (`test_v2`) ou documenter explicitement la
  réutilisation de `test_v1` comme simple contrôle de non-régression.

## 2. Préparer le candidat

1. Créer une branche dédiée : `git switch -c rf/v2`.
2. Récupérer / fournir le CSV brut CSIC (`data/raw/csic2010/csic_database.csv`)
   ou de nouvelles données labellisées.
3. Ajuster les paramètres dans `params.yaml` (nombre d'arbres, profondeur,
   `max_features`, etc.). La sortie candidate reste dans `models/candidates/`.
4. Lancer le pipeline DVC :

   ```bash
   dvc repro
   ```

   Il exécute :
   - `preprocess` → `data/processed_rf_v2/{train,val}.csv` + `reports/rf_v2/csic_preprocessing_summary.json` ;
   - `train_rf` → features handcrafted, entraînement, seuil validation, modèle
     candidat `models/candidates/random_forest.joblib`, métriques et figure.

5. En cas d'itération, modifier `params.yaml` et relancer `dvc repro`.
   Le gel v1 et ses fichiers restent intacts (les garde-fous refusent tout
   écrasement).

## 3. Valider avant gel

- Vérifier recall/precision/F1, FPR et matrice de confusion sur validation.
- Comparer au RF v1 (`reports/rf_val_metrics.json`).
- Faire une revue d'erreurs (faux positifs/négatifs) sans regarder `test_v1`/`test_v2`.
- Ne pas lancer `--eval-test` pendant la sélection.

## 4. Créer le gel v2

1. Copier le candidat validé vers un nouvel emplacement (ne pas écraser v1),
   par exemple `models/random_forest_v2.joblib`, et nouveau jeu de test
   `data/juiceshop_lab/test_v2.csv`.
2. Consigner les nouvelles empreintes SHA-256 et seuils dans
   `reports/model_freeze_v2.md`.
3. Mettre à jour les constantes de gel dans :
   - `src/models/random_forest.py` (`FROZEN_RF_SHA256`) ;
   - `serving/app/main.py` (`EXPECTED_RF_SHA256`, éventuellement seuil/alias) ;
   - `tests/test_api.py`, `tests/test_api_registry.py`, `tests/test_freeze*` ;
   - `.github/workflows/ci.yml` et `serving/README.md`.
4. Enregistrer la nouvelle version MLflow :

   ```bash
   python -m src.tracking.model_registry --model-path models/random_forest_v2.joblib
   ```

   puis poser l'alias `v2-freeze` sur la nouvelle version. Conserver l'alias
   `v1-freeze` sur la version 1 pour le rollback.
5. Évaluer **une seule fois** le jeu de test final avec le seuil gelé, puis
   committer et taguer :

   ```bash
   git tag -a v2-freeze -m "Gel Random Forest v2"
   git push origin rf/v2 --tags
   ```

## 5. Déployer et surveiller

- Mettre à jour `MODEL_PATH` (ou `MLFLOW_MODEL_ALIAS=v2-freeze`) dans l'environnement
  de serving ; redémarrer l'API après vérification du SHA.
- Surveiller le nouveau journal de prédictions et comparer au jeu de référence
  correspondant (les lignes de log portent `model_sha256` et `model_version`).
- Si régression en production : revenir à `v1-freeze` (tag Git + alias MLflow)
  sans réécrire l'historique.

## 6. Sécurité

Penser à révoquer tout secret ayant été exposé (ex. `gdrive_client_secret`
dans `.dvc/config.local`) et à utiliser des secrets GitHub/CI plutôt qu'un
fichier local.
