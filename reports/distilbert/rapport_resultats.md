# Résultats DistilBERT : détection d'injection SQL

- Mode : COMPLET | modèle : distilbert-base-uncased | max_len : 256
- Données : train = 10676, validation = 2669 (fichier : train.csv)
- Entraînement : 3 epoch(s), lr = 2e-05, batch = 32, durée = 2.2 min
- Latence : 25.0 ms / requête (GPU)

## Scores sur validation (classe injection)

| Configuration | Précision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| DistilBERT, seuil 0.5 | 0.9973 | 1.0000 | 0.9987 | 1.0000 |
| DistilBERT, seuil 0.21 | 0.9973 | 1.0000 | 0.9987 | 1.0000 |
| Baseline LogReg n-grammes | 1.0000 | 0.8838 | 0.9383 | 0.9958 |

## Interprétations

### Données
- Déséquilibre modéré (classe minoritaire = 27.7 %). La perte pondérée suffit ; surveiller Recall et PR-AUC plutôt que l'accuracy.
- La stratification est respectée (injection : 27.7 % en train, 27.7 % en validation) : les scores sont comparables.
- Aucun texte commun entre train et validation : pas de fuite directe.

### Tokenisation
- Longueur typique : 56 tokens (médiane), 143 au 95e percentile ; max_len retenu = 256.
- Troncature négligeable (0.00 % des séquences) : aucune perte d'information notable.
- Forte fragmentation (13.5 tokens par mot) : le vocabulaire de langage naturel de DistilBERT découpe les payloads en nombreux morceaux. C'est le risque évoqué dans l'hypothèse H2.

### Pondération des classes
- Poids de classes : normal = 0.69, injection = 1.80.
- Une erreur sur la classe « injection » coûte 2.6 fois plus cher dans la perte : le modèle est poussé à ne pas la négliger (impact direct sur le Recall si c'est l'injection).

### Entraînement
- Perte d'entraînement : 0.661 au début → 0.001 à la fin (elle a bien diminué : le modèle apprend).
- F1 de validation par epoch : [0.9808, 0.996, 0.9987] ; meilleur à l'epoch 3.
- Le F1 est stable en fin d'entraînement : convergence atteinte.

### Validation (seuil 0.5)
- Recall = 100.0 % : sur 740 injections réelles, 740 détectées et 0 manquées. Une injection manquée est une attaque non vue : c'est l'erreur la plus coûteuse pour un détecteur.
- Précision = 99.7 % : sur 742 alertes émises, 740 étaient de vraies injections et 2 de fausses alertes.
- Taux de fausses alertes = 0.10 % des requêtes normales, soit environ 1.0 pour 1000 requêtes normales. À relier au volume réel du trafic : un nombre élevé de fausses alertes use l'équipe de supervision.
- F1 = 0.999 (compromis entre Recall et Précision).
- Accuracy = 99.9 %, à comparer à 72.3 % pour un modèle trivial qui répond toujours la classe majoritaire : le gain réel est de 27.7 points.
- ROC-AUC = 1.0000, PR-AUC = 1.0000 : les scores séparent presque parfaitement les deux classes ; le choix du seuil est peu critique sur ce jeu.
- Score quasi parfait : à interpréter avec méfiance. Cela peut signaler un jeu trop facile, des labels déduits de règles simples ou un raccourci appris (shortcut learning). Seule l'évaluation sur Juice Shop dira si le modèle généralise (hypothèse H1).

### Distribution des scores
- Score moyen d'injection : 0.999 pour les vraies injections, 0.002 pour les normales.
- 0.1 % des prédictions sont incertaines (score entre 0.2 et 0.8).
- Le modèle est très tranché : ses scores sont presque toujours proches de 0 ou de 1.
- Sur 2 erreurs, 2 sont commises avec une forte confiance (score > 0.9 ou < 0.1). Ce sont les plus préoccupantes : le modèle se trompe sans le savoir.
- Une forte confiance sur la validation ne garantit pas la même confiance sur un autre domaine (Juice Shop) : un score élevé n'est pas une preuve.

### Seuil de décision
- Seuil abaissé à 0.21 : on déclenche l'alerte plus facilement. Variation par rapport à 0.5 : Recall +0.0 pts, Précision +0.0 pts.
- Le F1 reste à moins de 1 point de son maximum sur les seuils [0.05 ; 0.95] (largeur 0.90).
- Plateau large : le résultat est peu sensible au seuil, bon signe de robustesse.
- Rappel : ce seuil est réglé sur la validation. Les scores à ce seuil sont donc un peu optimistes.

### Analyse d'erreurs
- Les fausses alertes ne s'expliquent pas par des mots-clés SQL (0 % contre 0 %) : examiner le format, la longueur ou des caractères spéciaux.

### Explication agrégée (vraies injections détectées)
- Tokens les plus influents (vraies injections détectées) : and, ', morales, pi, *, ##ll, ##28, ##orra, ra, 48.
- Seulement 30 % de ces tokens sont des marqueurs SQL : le modèle utilise aussi d'autres indices (méthode, chemin, format). Risque de shortcut learning à vérifier avec INCLUDE_PATH = False.

### Comparaison avec la baseline
- F1 : DistilBERT 0.999 contre baseline TF-IDF + régression logistique 0.938 (écart +0.060). Recall : 1.000 contre 0.884 (+0.116).
- DistilBERT fait mieux que la baseline sur la validation. Ce gain doit être confirmé sur Juice Shop : une meilleure performance in-domain ne garantit pas une meilleure généralisation.
- Cette baseline est un point de repère rapide ; la baseline officielle du projet est celle de Maryame (metrics.py).
