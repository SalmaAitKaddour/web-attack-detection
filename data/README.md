# Données du projet

Ce dossier décrit les jeux de données utilisés. Les fichiers volumineux ou régénérables ne sont pas versionnés (voir `.gitignore`).

## Règle d'or
- **Entraînement et validation** : CSIC 2010 uniquement.
- **Test** : trafic OWASP Juice Shop collecté dans notre lab local (`test_v1.csv`).
- `test_v1.csv` n'est **jamais** utilisé pour entraîner, régler un hyperparamètre ou choisir un seuil. Il est évalué **une seule fois**, après le gel des modèles.

## 1. CSIC 2010 (entraînement / validation)
Source : jeu public CSIC 2010 (requêtes HTTP normales et anormales).

Préparation (`python -m src.preprocessing.build_csic`, à lancer depuis la racine) :

| Étape | Lignes |
|---|---|
| Lignes brutes | 61 065 |
| Anomalies qui ne sont pas des injections SQL (retirées) | 19 918 |
| Doublons exacts (retirés) | 27 802 |
| **Jeu nettoyé** | **13 345** (27,7 % d'injections) |
| Train (80 %) | 10 676 |
| Validation (20 %) | 2 669 |

Split stratifié, `seed = 42`. Fichiers : `data/processed/train.csv`, `data/processed/val.csv`.
La normalisation des requêtes est dans `src/preprocessing/normalize.py`.

## 2. OWASP Juice Shop (test)
### Collecte
- Lab Docker isolé : conteneur Juice Shop derrière un proxy nginx (accès via `127.0.0.1:8080`).
- nginx écrit des logs JSON dans `lab/juice_shop/logs/*.log`.
- Aucun test n'est fait contre un système tiers.

### Étiquetage
- L'étiquette vient des en-têtes `X-Label`, `X-Scenario`, `X-Run` envoyés par nos générateurs.
- Elle ne dépend **jamais** de la réponse du serveur : une attaque qui échoue reste `1`, une requête normale qui provoque une erreur reste `0`.
- Le champ `status` ne doit **pas** être utilisé comme variable du modèle.

### Construction
1. `lab/generators/build_dataset.py` lit tous les logs, exclut les runs de test (`test`, `268ee2`, `f28eec`, `m4_test`) et supprime les doublons exacts (clé : méthode, chemin, paramètres, corps, étiquette).
2. `lab/generators/freeze_test_set.py` limite à 300 lignes (`cap`) les scénarios très répétitifs (`register`, `login_valid`, `login_wrong_password`, `basket_add`, `basket_view`), `seed = 42`.

### Version figée : `test_v1.csv`
| | |
|---|---|
| Lignes | 6 850 |
| Normales (0) | 6 119 |
| Injections SQL (1) | 731 (10,7 %) |
| SHA-256 | `e3d6b3b075a5f24693d0164bddaef1938e1b8a94a1deab451c55ede6450ec3b9` |

Vérifier l'empreinte (PowerShell) :
`Get-FileHash data\juiceshop_lab\test_v1.csv -Algorithm SHA256`

Ce fichier est versionné volontairement (exception dans `.gitignore`) : il est partagé par toute l'équipe. **Ne le modifiez pas.** Si l'empreinte change, ce n'est plus le même test.

## 3. Limites connues (à reprendre dans le rapport)
- Les 731 attaques ne représentent qu'environ **187 couples (point d'entrée, charge utile) distincts** après normalisation (~30 familles de charges, 6 points d'entrée, plusieurs transformations). La diversité est limitée.
- Les requêtes normales sont générées par scripts : moins variées que du vrai trafic utilisateur.
- Décalage de domaine entre CSIC 2010 (entraînement) et Juice Shop (test) : les scores sur la validation CSIC ne se transposent pas tels quels.
- Seule l'injection SQL est couverte (OWASP Top 10:2025, A05).