"""Génère notebooks/projet3_audit_equite.ipynb (le notebook est ensuite exécuté)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Projet 3 — Audit d'équité d'un modèle de décision et mitigation
**Module MLOps — IA responsable (M. AIRAJ, ISDIA3 2026/2027)**

**Question :** un modèle peut avoir une bonne exactitude globale tout en traitant moins bien un groupe de personnes. On audite ces écarts, on les corrige et on mesure ce que la correction coûte.

**Protocole :**
1. Jeu **Adult Income** (UCI) : prédire si le revenu dépasse 50 K$. Une prédiction positive joue le rôle d'une **décision favorable** (par ex. un crédit accordé). L'**attribut sensible** est `sex`.
2. Découpage **60 / 20 / 20** stratifié sur (cible, sexe) : *train* pour entraîner, *validation* pour régler les seuils par groupe, *test* pour l'évaluation finale.
3. Modèle de référence : **régression logistique** (one-hot + standardisation).
4. Audit par groupe : taux de sélection, TPR, FPR → écart de **parité démographique**, écart d'**égalité des chances**, avec intervalles de confiance bootstrap.
5. Mitigations : ignorance (contre-exemple), **pondération** (pré-traitement), **seuils par groupe** (post-traitement, Fairlearn), ExponentiatedGradient (en-traitement, bonus).
6. Compromis équité / performance, discussion et recommandation.""")

code("""import sys, warnings; sys.path.insert(0, '..'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from IPython.display import Image, display
from src.data import load_adult, split, xy
from src import metrics as M, mitigation as MI
pd.set_option('display.precision', 3)""")

md("## 1. Données et modèle de référence")
code("""df = load_adult()
print(df.shape)
display(df.groupby('sex')['y'].agg(effectif='size', taux_revenu_sup_50K='mean'))""")
md("""Dès les données, le **taux de base** n'est pas le même : environ 31 % des hommes gagnent plus de 50 K$, contre environ 11 % des femmes. Ce déséquilibre vient des données historiques (recensement de 1994), pas du modèle. C'est ce qui va rendre certaines métriques d'équité incompatibles entre elles (partie 5).""")
code("""train, val, test = split(df)
Xtr, ytr, Atr = xy(train); Xva, yva, Ava = xy(val); Xte, yte, Ate = xy(test)
base = MI.fit_baseline(Xtr, ytr)
p_base = base.predict(Xte)
pd.Series(M.summary(yte, p_base, Ate))""")

md("## 2. Audit d'équité du modèle de référence")
code("""display(M.group_report(yte, p_base, Ate))
M.bootstrap_ci(yte, p_base, Ate, n_boot=300)""")
code("display(Image('../reports/figures/fig1_audit_reference.png'))")
md("""**Lecture :**
- **Parité démographique :** le modèle accorde la décision favorable à environ 27 % des hommes et 8 % des femmes. L'écart est d'environ **0,18** et le ratio d'environ **0,30**, très loin de la règle des 4/5 (≥ 0,8). L'IC à 95 % exclut 0 : ce n'est pas du bruit.
- Le modèle **amplifie** l'écart des données : chez les femmes, le taux de sélection (8 %) est inférieur au taux de base (11 %).
- **Égalité des chances :** parmi les personnes qui gagnent vraiment plus de 50 K$, environ 62 % des hommes sont détectés contre 53 % des femmes. L'écart de TPR vaut environ 0,09, mais son IC est large (de 0,02 à 0,16), car il n'y a qu'environ 230 femmes positives dans le test.
- **FPR :** les hommes reçoivent plus souvent une décision favorable « à tort » (11 % contre 3 %).""")
code("display(Image('../reports/figures/fig2_scores_par_groupe.png'))")
md("Les scores des femmes sont concentrés près de 0. Avec un **seuil unique à 0,5**, les deux groupes ne sont donc pas traités de la même façon : c'est sur ce point qu'agissent les méthodes de post-traitement.")

md("### Audit intersectionnel (sexe × race)")
code("""race_bin = np.where(test['race']=='White','White','Non-White')
M.group_report(yte, p_base, test['sex'].to_numpy() + ' / ' + race_bin)""")
md("Les écarts s'additionnent : les femmes non blanches ont un taux de sélection d'environ 5 %, contre 28 % pour les hommes blancs. Un audit qui ne regarde qu'un seul attribut sous-estime donc le problème.")

md("## 3. Mitigations")
md("""### 3.0 Contre-exemple : « équité par ignorance »
On retire la colonne `sex`. Si les autres variables permettent de deviner le sexe (ce sont des **proxys**), le biais reste.""")
code("""unaware = MI.fit_unaware(Xtr, ytr)
p_un = MI.predict('ignorance (sans sexe)', unaware, Xte, Ate)
print('DP référence :', round(M.summary(yte,p_base,Ate)['dp_diff'],3), '| DP sans sexe :', round(M.summary(yte,p_un,Ate)['dp_diff'],3))
print(pd.crosstab(test['relationship'], test['sex']))""")
md("""L'écart ne bouge presque pas (de 0,185 à 0,178). La variable `relationship` contient *Husband* et *Wife*, qui sont des proxys presque parfaits du sexe. Un classifieur retrouve le sexe avec environ **85 %** d'exactitude sans la colonne `sex` (voir `reports/decision.json`). **Supprimer l'attribut sensible ne suffit pas.**""")

md("""### 3.1 Pré-traitement : pondération des exemples (reweighing)
Chaque exemple reçoit le poids $w(a,y) = \\frac{P(A=a)\\,P(Y=y)}{P(A=a, Y=y)}$. Après pondération, $A$ et $Y$ sont indépendants dans les données d'entraînement.""")
code("""w = MI.reweighing_weights(ytr, Atr)
display(pd.DataFrame({'sexe':Atr,'y':ytr,'poids':w}).groupby(['sexe','y'])['poids'].first())
rw, _ = MI.fit_reweighed(Xtr, ytr, Atr)
p_rw = rw.predict(Xte)
display(M.group_report(yte, p_rw, Ate)); pd.Series(M.summary(yte, p_rw, Ate))""")
md("Les femmes à revenu supérieur à 50 K$ pèsent environ 2,2 fois plus. L'écart DP est **divisé par 2** (de 0,185 à environ 0,09) pour une perte d'exactitude d'environ 0,5 point. En contrepartie, l'écart de TPR **s'inverse** : il passe en faveur des femmes (0,69 contre 0,54).")

md("""### 3.2 Post-traitement : seuils de décision par groupe (Fairlearn `ThresholdOptimizer`)
Le modèle reste le même. On choisit **un seuil par sexe** sur le jeu de **validation**, en maximisant l'exactitude sous une contrainte. On teste deux contraintes :
- `demographic_parity` : les taux de sélection sont égaux ;
- `true_positive_rate_parity` : les TPR sont égaux (égalité des chances).""")
code("""res = {}
for c, nom in [('demographic_parity','seuils par groupe - parité démo.'),
               ('true_positive_rate_parity','seuils par groupe - égalité chances')]:
    to = MI.fit_threshold(base, Xva, yva, Ava, c)
    p = MI.predict('seuils', to, Xte, Ate)
    res[nom] = M.summary(yte, p, Ate)
    print('\\n', nom); display(M.group_report(yte, p, Ate))
pd.DataFrame(res).T""")

md("### 3.3 Tableau comparatif (calculé par `python -m src.run_pipeline`)")
code("pd.read_csv('../reports/comparaison_methodes.csv', index_col=0)")
code("display(Image('../reports/figures/fig4_avant_apres.png'))")

md("## 4. Compromis équité / performance")
code("display(Image('../reports/figures/fig3_compromis_equite_performance.png'))")
md("""La courbe grise vient d'**ExponentiatedGradient** quand on fait varier la tolérance `eps`. Plus on impose la parité, plus l'exactitude baisse : de 0,846 sans contrainte à environ 0,829 avec une parité presque parfaite.

**Point clé (graphique de droite) :** les méthodes qui atteignent la parité démographique **dégradent** l'égalité des chances, dont l'écart passe de 0,09 à environ 0,35. Inversement, la méthode qui égalise les TPR garde un écart DP d'environ 0,16. **On ne peut pas avoir les deux.**""")

md("""## 5. Discussion

### 5.1 Pourquoi deux métriques raisonnables ne peuvent pas être satisfaites en même temps
Notons $p_a = P(Y=1\\mid A=a)$ le taux de base du groupe $a$. Le taux de sélection s'écrit :
$$P(\\hat Y=1\\mid A=a) = \\mathrm{TPR}_a\\,p_a + \\mathrm{FPR}_a\\,(1-p_a).$$
- Supposons l'**égalité des chances** (et même les *equalized odds* : TPR et FPR égaux entre groupes). Le taux de sélection est alors une fonction de $p_a$. Si $p_{H}\\neq p_{F}$ (0,31 contre 0,11 ici), les taux de sélection **ne peuvent pas** être égaux, sauf pour un classifieur trivial ou parfait.
- Supposons au contraire la **parité démographique** avec des taux de base différents. Le modèle doit alors accepter des femmes à tort (FPR en hausse) ou refuser des hommes qualifiés (TPR en baisse) : l'égalité des chances est rompue. C'est exactement ce qu'on observe (TPR femmes 0,80 contre hommes 0,43).

Ce résultat d'impossibilité est connu (Kleinberg et al., 2016 ; Chouldechova, 2017). Il n'y a donc pas de « bonne » métrique en soi : **le choix est normatif**, ce n'est pas une question technique.

### 5.2 Recommandation
- **Contexte « crédit », où le taux de base est considéré comme légitime :** nous recommandons les **seuils par groupe avec égalité des chances**. L'exactitude passe de 0,846 à 0,843 (–0,3 point), le F1 s'améliore même légèrement, et l'écart de TPR passe de 0,09 à 0,01. Toute personne solvable a la même chance d'être acceptée, quel que soit son sexe.
- **Si l'on considère que le taux de base reflète une discrimination historique** (écart salarial), on peut viser la **parité démographique**. Nous recommandons alors **ExponentiatedGradient** plutôt que les seuils : à parité équivalente, son exactitude est meilleure (0,833 contre 0,826) et il n'a pas besoin du sexe au moment de la prédiction.

**Limites et précautions :**
- Les seuils par groupe **utilisent le sexe au moment de la décision**, ce qui peut être juridiquement interdit (traitement explicitement différencié). Il faut le valider avec le service juridique.
- `ThresholdOptimizer` produit des décisions **randomisées** pour certains scores. Cela se justifie mal auprès d'un client.
- Les métriques sont mesurées sur un échantillon ; les IC sont larges pour les sous-groupes rares (intersection).
- Les données datent de **1994** et sont américaines. L'attribut sexe y est **binaire**. La cible « revenu » ne mesure pas la solvabilité réelle.
- En production, il faut **surveiller** ces métriques dans le temps, car la population et les taux de base dérivent (lien avec le monitoring MLOps). Toutes les exécutions sont tracées dans **MLflow**.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/projet3_audit_equite.ipynb")
print("ok")
