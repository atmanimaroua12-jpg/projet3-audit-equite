"""Métriques de performance et d'équité.

Définitions (A = groupe sensible, Ŷ = décision, Y = vérité) :
- taux de sélection        P(Ŷ=1 | A=a)
- TPR (vrais positifs)     P(Ŷ=1 | Y=1, A=a)   -> « parmi les gens qui méritent le crédit, combien l'obtiennent »
- FPR (faux positifs)      P(Ŷ=1 | Y=0, A=a)   -> « parmi ceux qui ne le méritent pas, combien l'obtiennent quand même »

- Écart de parité démographique (DP)  = max_a sel(a) - min_a sel(a)
- Ratio de parité (disparate impact)  = min_a sel(a) / max_a sel(a)   (règle des 4/5 : >= 0.8)
- Écart d'égalité des chances (EOpp)  = max_a TPR(a) - min_a TPR(a)
- Écart d'equalized odds (EOdds)      = max(écart TPR, écart FPR)
"""
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame, demographic_parity_difference, demographic_parity_ratio,
    equalized_odds_difference, false_positive_rate, selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def _tpr_gap(y, yhat, a):
    mf = MetricFrame(metrics=true_positive_rate, y_true=y, y_pred=yhat, sensitive_features=a)
    return float(mf.difference())


def group_report(y, yhat, a) -> pd.DataFrame:
    """Tableau par groupe : effectif, taux de base, sélection, TPR, FPR, exactitude."""
    mf = MetricFrame(
        metrics={
            "taux_base_P(Y=1)": lambda yt, yp: np.mean(yt),
            "taux_selection": selection_rate,
            "TPR": true_positive_rate,
            "FPR": false_positive_rate,
            "exactitude": accuracy_score,
        },
        y_true=y, y_pred=yhat, sensitive_features=a,
    )
    out = mf.by_group.copy()
    out.index.name = "groupe"
    out.insert(0, "effectif", pd.Series(a).value_counts().reindex(out.index).values)
    return out


def summary(y, yhat, a) -> dict:
    """Résumé global performance + équité, utilisé pour comparer les méthodes."""
    return {
        "accuracy": accuracy_score(y, yhat),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "f1": f1_score(y, yhat),
        "selection_rate": float(np.mean(yhat)),
        "dp_diff": demographic_parity_difference(y, yhat, sensitive_features=a),
        "dp_ratio": demographic_parity_ratio(y, yhat, sensitive_features=a),
        "eopp_diff": _tpr_gap(y, yhat, a),
        "eodds_diff": equalized_odds_difference(y, yhat, sensitive_features=a),
    }


def bootstrap_ci(y, yhat, a, n_boot=500, seed=0, alpha=0.05) -> pd.DataFrame:
    """Intervalles de confiance bootstrap (percentile) des métriques de `summary`.

    Sert à vérifier qu'un écart n'est pas juste du bruit d'échantillonnage.
    """
    rng = np.random.default_rng(seed)
    y, yhat, a = np.asarray(y), np.asarray(yhat), np.asarray(a)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rows.append(summary(y[idx], yhat[idx], a[idx]))
    boot = pd.DataFrame(rows)
    point = pd.Series(summary(y, yhat, a))
    return pd.DataFrame({
        "valeur": point,
        "IC_bas": boot.quantile(alpha / 2),
        "IC_haut": boot.quantile(1 - alpha / 2),
    })
