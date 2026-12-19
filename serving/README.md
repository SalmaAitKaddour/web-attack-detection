# API de détection d'attaques web (FastAPI)

Recharge le Random Forest gelé `v1-freeze` (39 features handcrafted, seuil 0,5921)
sans réentraînement. Le prétraitement est identique à l'entraînement :
`normalize_request` puis `extract_features`.

## Prérequis

- Python 3.11 + scikit-learn 1.6.1 (environnement du gel : le pickle ne se charge
  pas avec scikit-learn 1.10) ;
- l'artefact gelé `random_forest.joblib` (SHA-256
  `BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17`), qui n'est
  pas versionné dans Git.

## Lancer

```bash
MODEL_PATH=/chemin/vers/random_forest.joblib \
  uvicorn serving.app.main:app --host 0.0.0.0 --port 8000
```

Par défaut, `MODEL_PATH` vaut `models/random_forest.joblib`. Si le fichier est
absent ou n'a pas l'empreinte du gel, l'API refuse de démarrer.

## Endpoints

- `GET /health` : état du service, empreinte du modèle, seuil, nombre de features ;
- `POST /predict` : probabilité d'injection et label.

### Deux formes de requête

1. Requête brute (recommandé : l'API normalise elle-même) :

```json
{"method": "GET", "url": "/rest/products/search?q=1' or 1=1--", "body": ""}
```

2. Requête déjà normalisée (`method + url + body`, minuscules) :

```json
{"text": "get /rest/products/search?q=1' or 1=1--"}
```

Ne pas mélanger les deux formes (réponse 422).

### Réponse de `/predict`

```json
{"label": 1, "score": 0.932908, "threshold": 0.5920564865853702}
```

`label = 1` si `score >= threshold` (injection), sinon `0`.

## Tests

```bash
MODEL_PATH=/chemin/vers/random_forest.joblib pytest tests/test_api.py
```

Sans modèle gelé accessible, les tests dépendant du modèle sont ignorés (`skip`).

## Docker (étape suivante)

L'image doit recevoir le modèle gelé (copie dans `models/` avant le build, ou
volume monté + variable `MODEL_PATH`). Le `Dockerfile` actuel installe tout
`requirements.txt` (torch, transformers...) : à alléger pour ne garder que le
nécessaire à l'API.
