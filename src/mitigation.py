"""Modèle de référence et méthodes de mitigation.

Trois familles de mitigation (toutes demandées / suggérées par le sujet) :
1. PRÉ-traitement  : pondération des exemples (reweighing, Kamiran & Calders 2012)
2. EN-traitement   : ExponentiatedGradient de Fairlearn (Agarwal et al. 2018) - bonus
3. POST-traitement : seuils de décision par groupe (ThresholdOptimizer, Hardt et al. 2016)

Plus un « faux remède » à montrer : l'équité par ignorance (supprimer la colonne sexe).
"""
import numpy as np
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC, SEED


def preprocessor(drop=()):
    num = [c for c in NUMERIC if c not in drop]
    cat = [c for c in CATEGORICAL if c not in drop]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
    ])


def make_model(drop=()):
    """Régression logistique : simple, rapide, interprétable -> idéale pour un audit."""
    return Pipeline([
        ("prep", preprocessor(drop)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


# ---------------------------------------------------------------- 0. Référence
def fit_baseline(X, y):
    return make_model().fit(X, y)


# ------------------------------------------------- « faux remède » : ignorance
def fit_unaware(X, y):
    """Supprime `sex` des entrées. Le modèle peut toujours deviner le sexe via
    des variables proxy (relationship = Husband/Wife, occupation, heures...)."""
    return make_model(drop=("sex",)).fit(X.drop(columns=["sex"]), y)


# ------------------------------------------------ 1. Pré-traitement : pondération
def reweighing_weights(y, a):
    """Poids w(a, y) = P(A=a) * P(Y=y) / P(A=a, Y=y).

    Après pondération, A et Y deviennent statistiquement indépendants dans les
    données d'entraînement : les femmes à revenu >50K (sous-représentées) pèsent
    plus, les hommes à revenu >50K pèsent moins.
    """
    y, a = np.asarray(y), np.asarray(a)
    w = np.empty(len(y), dtype=float)
    for g in np.unique(a):
        for c in (0, 1):
            m = (a == g) & (y == c)
            w[m] = (np.mean(a == g) * np.mean(y == c)) / np.mean(m)
    return w


def fit_reweighed(X, y, a):
    w = reweighing_weights(y, a)
    return make_model().fit(X, y, clf__sample_weight=w), w


# ------------------------------------------- 3. Post-traitement : seuils par groupe
def fit_threshold(model, X_val, y_val, a_val, constraint):
    """Choisit un seuil (éventuellement randomisé) par groupe sur la validation.

    constraint = "demographic_parity"       -> mêmes taux de sélection
               = "true_positive_rate_parity" -> mêmes TPR (égalité des chances)
    Remarque : le modèle a besoin de A au moment de la prédiction.
    """
    to = ThresholdOptimizer(
        estimator=model, constraints=constraint, objective="accuracy_score",
        prefit=True, predict_method="predict_proba",
    )
    return to.fit(X_val, y_val, sensitive_features=a_val)


# -------------------------------------------- 2. En-traitement (bonus) : réductions
class _PrepLR:
    """Petit wrapper : ExponentiatedGradient appelle fit(X, y, sample_weight=...)."""

    def __init__(self):
        self.pipe = make_model()

    def fit(self, X, y, sample_weight=None):
        self.pipe.fit(X, y, clf__sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.pipe.predict(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


def fit_expgrad(X, y, a, eps=0.01):
    eg = ExponentiatedGradient(_PrepLR(), constraints=DemographicParity(difference_bound=eps),
                               eps=eps, max_iter=50)
    return eg.fit(X, y, sensitive_features=a)


def predict(name, model, X, a):
    """Prédiction uniforme pour toutes les méthodes."""
    if name == "ignorance (sans sexe)":
        return model.predict(X.drop(columns=["sex"]))
    if name.startswith("seuils"):
        return model.predict(X, sensitive_features=a, random_state=SEED)
    if name.startswith("ExpGrad"):
        return model.predict(X, random_state=SEED)
    return model.predict(X)
