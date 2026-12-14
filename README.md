# Projet 3 — Audit d'équité d'un modèle de décision et mitigation

Module MLOps — IA responsable (ISDIA3, 2026/2027)

Ce projet audite un modèle de décision (proxy d'un octroi de crédit) sur le jeu **Adult Income**. On mesure les écarts de traitement entre femmes et hommes, on les corrige avec **Fairlearn**, et on mesure le coût de cette correction en performance. Toutes les exécutions sont tracées dans **MLflow**.

## Résultats principaux (jeu de test, n = 6 513)

| Méthode | Exactitude | Écart parité démo. | Ratio parité | Écart égalité des chances (TPR) |
|---|---|---|---|---|
| Référence (régression logistique) | 0,846 | 0,185 | 0,30 | 0,092 |
| Ignorance (sans la colonne sexe) | 0,845 | 0,178 | 0,32 | 0,067 |
| Pondération (reweighing) | 0,841 | 0,089 | 0,60 | 0,149 |
| Seuils par groupe – parité démographique | 0,826 | **0,009** | 0,95 | 0,368 |
| Seuils par groupe – égalité des chances | **0,843** | 0,157 | 0,42 | **0,013** |
| ExponentiatedGradient (parité, eps = 0,01) | 0,833 | 0,015 | 0,92 | 0,336 |

**Conclusions :**
- Le modèle de référence accepte 27 % des hommes contre 8 % des femmes. Il **amplifie** l'écart déjà présent dans les données (taux de base de 31 % contre 11 %).
- Retirer la colonne `sex` ne sert presque à rien : le sexe se déduit des autres variables avec environ 85 % d'exactitude (par exemple `relationship` = Husband/Wife).
- On ne peut pas satisfaire en même temps la parité démographique et l'égalité des chances quand les taux de base diffèrent. Le graphique de compromis le montre (`reports/figures/fig3_*`).
- **Recommandation :** pour un usage de type crédit, les seuils par groupe sous contrainte d'égalité des chances coûtent –0,3 point d'exactitude pour un écart de TPR ramené à 0,01. Il faut cependant valider juridiquement l'usage du sexe au moment de la décision. Le détail est dans le notebook, partie 5.

## Arborescence

```
data/adult.data              jeu UCI Adult (32 561 lignes, licence CC BY 4.0)
src/data.py                  chargement, nettoyage, découpage 60/20/20 stratifié
src/metrics.py               métriques par groupe, écarts d'équité, IC bootstrap
src/mitigation.py            référence, ignorance, reweighing, ThresholdOptimizer, ExponentiatedGradient
src/run_pipeline.py          pipeline complet : entraînement, audit, figures, MLflow, décision
tests/test_fairness.py       tests unitaires (métriques calculées à la main, reweighing, découpage)
notebooks/projet3_audit_equite.ipynb   notebook commenté (protocole, résultats, discussion)
make_notebook.py             régénère le notebook
reports/                     CSV de résultats, decision.json, figures/
```

## Tout relancer

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                  # 4 tests, environ 5 s
python -m src.run_pipeline                 # environ 2 min (la courbe de compromis est la partie la plus longue)
jupyter nbconvert --to notebook --execute --inplace notebooks/projet3_audit_equite.ipynb

mlflow ui --backend-store-uri sqlite:///mlflow.db   # puis http://127.0.0.1:5000
```

Toutes les graines aléatoires sont fixées à 42 : les résultats sont reproductibles.

## Choix méthodologiques

- **Décision favorable** = prédiction `>50K`. **Attribut sensible** = `sex`. La race n'est utilisée que pour l'audit intersectionnel.
- On retire `fnlwgt` (poids de sondage) et `education` (doublon de `education_num`).
- On utilise un jeu de **validation** pour régler les seuils par groupe : on ne règle jamais les seuils sur les données d'entraînement, ni sur le test.
- Les **seuils de gouvernance** (`run_pipeline.py`) sont : écart d'équité ≤ 0,05 et perte d'exactitude ≤ 2 points par rapport à la référence.

## Limites

Les données datent de 1994 (États-Unis), le sexe y est codé de façon binaire, et la cible « revenu » n'est qu'un proxy de la solvabilité. Les décisions de `ThresholdOptimizer` sont randomisées et ont besoin de l'attribut sensible au moment de la prédiction. Les IC bootstrap sont larges pour les petits sous-groupes.
