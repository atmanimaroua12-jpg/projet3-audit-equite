"""Pipeline complet : données -> modèle de référence -> audit -> mitigations ->
compromis équité/performance -> journalisation MLflow -> rapports.

Lancement :  python -m src.run_pipeline
Sorties   :  reports/*.csv, reports/figures/*.png, mlflow.db (+ mlartifacts/)
"""
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from . import metrics as M
from . import mitigation as MI
from .data import ROOT, SEED, load_adult, split, xy

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Seuils de « gouvernance » utilisés pour la recommandation finale.
DP_MAX = 0.05        # écart de parité démographique toléré
EOPP_MAX = 0.05      # écart d'égalité des chances toléré
ACC_LOSS_MAX = 0.02  # perte d'exactitude acceptée vs le modèle de référence

COLORS = {"Female": "#c2410c", "Male": "#1d4ed8"}


def main():
    np.random.seed(SEED)
    df = load_adult()
    train, val, test = split(df)
    Xtr, ytr, Atr = xy(train)
    Xva, yva, Ava = xy(val)
    Xte, yte, Ate = xy(test)
    print(f"train={len(train)}  val={len(val)}  test={len(test)}")

    # ---------------------------------------------------------- 1. Modèles
    t0 = time.time()
    base = MI.fit_baseline(Xtr, ytr)
    models = {
        "référence": base,
        "ignorance (sans sexe)": MI.fit_unaware(Xtr, ytr),
        "pondération (reweighing)": MI.fit_reweighed(Xtr, ytr, Atr)[0],
        "seuils par groupe - parité démo.": MI.fit_threshold(base, Xva, yva, Ava, "demographic_parity"),
        "seuils par groupe - égalité chances": MI.fit_threshold(base, Xva, yva, Ava, "true_positive_rate_parity"),
        "ExpGrad (parité démo., eps=0.01)": MI.fit_expgrad(Xtr, ytr, Atr, eps=0.01),
    }
    print(f"entraînement : {time.time() - t0:.1f}s")

    # ---------------------------------------------------------- 2. Évaluation sur test
    preds = {n: MI.predict(n, m, Xte, Ate) for n, m in models.items()}
    summ = pd.DataFrame({n: M.summary(yte, p, Ate) for n, p in preds.items()}).T
    groups = pd.concat({n: M.group_report(yte, p, Ate) for n, p in preds.items()})
    summ.round(4).to_csv(REPORTS / "comparaison_methodes.csv")
    groups.round(4).to_csv(REPORTS / "metriques_par_groupe.csv")
    print("\n=== Comparaison des méthodes (jeu de test) ===")
    print(summ.round(3).to_string())

    # IC bootstrap pour la référence et la meilleure mitigation
    ci_base = M.bootstrap_ci(yte, preds["référence"], Ate)
    ci_base.round(4).to_csv(REPORTS / "ic_bootstrap_reference.csv")
    print("\n=== Référence : IC 95 % bootstrap ===")
    print(ci_base.round(3).to_string())

    # Audit secondaire : race et intersection sexe x race (référence)
    race_bin = np.where(test["race"] == "White", "White", "Non-White")
    inter = test["sex"].to_numpy() + " / " + race_bin
    rep_race = M.group_report(yte, preds["référence"], race_bin)
    rep_inter = M.group_report(yte, preds["référence"], inter)
    rep_race.round(4).to_csv(REPORTS / "audit_race.csv")
    rep_inter.round(4).to_csv(REPORTS / "audit_intersection_sexe_race.csv")
    print("\n=== Audit intersectionnel (référence) ===")
    print(rep_inter.round(3).to_string())

    # Preuve des variables proxy : peut-on prédire le sexe sans la colonne sexe ?
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    proxy = Pipeline([("prep", MI.preprocessor(drop=("sex",))),
                      ("clf", LogisticRegression(max_iter=2000))])
    proxy.fit(Xtr.drop(columns=["sex"]), Atr)
    proxy_acc = float((proxy.predict(Xte.drop(columns=["sex"])) == Ate).mean())
    print(f"\nPrédiction du sexe à partir des autres variables : exactitude = {proxy_acc:.3f}")

    # ---------------------------------------------------------- 3. Courbe de compromis
    curve = []
    for eps in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
        eg = MI.fit_expgrad(Xtr, ytr, Atr, eps=eps)
        p = eg.predict(Xte, random_state=SEED)
        curve.append({"eps": eps, **M.summary(yte, p, Ate)})
    curve = pd.DataFrame(curve)
    curve.round(4).to_csv(REPORTS / "courbe_compromis_expgrad.csv", index=False)

    # ---------------------------------------------------------- 4. Recommandation
    acc_ref = summ.loc["référence", "accuracy"]
    ok = summ[(summ.dp_diff <= DP_MAX) | (summ.eopp_diff <= EOPP_MAX)]
    ok = ok[acc_ref - ok.accuracy <= ACC_LOSS_MAX]
    decision = {
        "seuils": {"DP_MAX": DP_MAX, "EOPP_MAX": EOPP_MAX, "ACC_LOSS_MAX": ACC_LOSS_MAX},
        "candidats_conformes": ok.index.tolist(),
        "exactitude_reference": round(acc_ref, 4),
        "proxy_sexe_exactitude": round(proxy_acc, 4),
    }
    (REPORTS / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2))
    print("\n=== Candidats conformes ===", ok.index.tolist())

    # ---------------------------------------------------------- 5. Figures
    make_figures(summ, groups, curve, models, Xte, Ate, rep_inter)

    # ---------------------------------------------------------- 6. MLflow
    log_mlflow(summ, decision)
    print("\nTerminé. Voir reports/ et `mlflow ui --backend-store-uri sqlite:///mlflow.db`")


def make_figures(summ, groups, curve, models, Xte, Ate, rep_inter):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1 - audit de la référence par groupe
    g = groups.loc["référence"][["taux_base_P(Y=1)", "taux_selection", "TPR", "FPR"]]
    ax = g.T.plot.bar(color=[COLORS[c] for c in g.index], figsize=(7, 4), rot=0)
    ax.set_title("Modèle de référence : métriques par sexe (test)")
    ax.set_ylabel("taux"); ax.legend(title="sexe")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "fig1_audit_reference.png"); plt.close()

    # Fig 2 - distribution des scores par groupe
    proba = models["référence"].predict_proba(Xte)[:, 1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for grp in ["Male", "Female"]:
        ax.hist(proba[Ate == grp], bins=40, alpha=.55, density=True, label=grp, color=COLORS[grp])
    ax.axvline(.5, color="k", ls="--", lw=1, label="seuil 0,5")
    ax.set_xlabel("score P(>50K)"); ax.set_ylabel("densité"); ax.legend()
    ax.set_title("Distribution des scores du modèle par sexe")
    plt.tight_layout(); plt.savefig(FIG / "fig2_scores_par_groupe.png"); plt.close()

    # Fig 3 - compromis équité / performance
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    markers = ["o", "X", "s", "^", "v", "D"]
    for ax, col, lab in [(axes[0], "dp_diff", "écart de parité démographique"),
                         (axes[1], "eopp_diff", "écart d'égalité des chances (TPR)")]:
        ax.plot(curve[col], curve["accuracy"], "-", color="#9ca3af", lw=1.5,
                label="ExpGrad, eps variable", zorder=1)
        for (name, r), mk in zip(summ.iterrows(), markers):
            ax.scatter(r[col], r["accuracy"], s=80, marker=mk, label=name, zorder=2)
        ax.axvline(DP_MAX if col == "dp_diff" else EOPP_MAX, color="k", ls=":", lw=1)
        ax.set_xlabel(f"{lab}  (← plus équitable)"); ax.set_ylabel("exactitude (test)")
    axes[0].set_title("Exactitude vs parité démographique")
    axes[1].set_title("Exactitude vs égalité des chances")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(FIG / "fig3_compromis_equite_performance.png"); plt.close()

    # Fig 4 - avant / après : taux de sélection et TPR par groupe
    sel = groups["taux_selection"].unstack()
    tpr = groups["TPR"].unstack()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, d, t in [(axes[0], sel, "Taux de sélection par sexe"), (axes[1], tpr, "TPR par sexe")]:
        d = d.loc[summ.index]
        d.plot.barh(ax=ax, color=[COLORS[c] for c in d.columns])
        ax.set_title(t); ax.invert_yaxis(); ax.legend(title="sexe", loc="lower right")
    plt.tight_layout(); plt.savefig(FIG / "fig4_avant_apres.png"); plt.close()

    # Fig 5 - intersection sexe x race
    ax = rep_inter["taux_selection"].sort_values().plot.barh(color="#6b7280", figsize=(7, 3.2))
    ax.set_title("Taux de sélection (référence) : sexe × race"); ax.set_xlabel("taux de sélection")
    plt.tight_layout(); plt.savefig(FIG / "fig5_intersection.png"); plt.close()


def log_mlflow(summ, decision):
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("projet3-audit-equite")
    with mlflow.start_run(run_name="pipeline-complet"):
        mlflow.log_params({"seed": SEED, "split": "60/20/20", "modele": "LogisticRegression",
                           "attribut_sensible": "sex", **decision["seuils"]})
        for name, row in summ.iterrows():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_param("methode", name)
                mlflow.log_metrics({k: float(v) for k, v in row.items()})
                mlflow.set_tag("conforme", str(name in decision["candidats_conformes"]))
        mlflow.log_artifacts(str(REPORTS), artifact_path="reports")


if __name__ == "__main__":
    main()
