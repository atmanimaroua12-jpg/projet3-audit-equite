"""Tests unitaires : on vérifie nos métriques « à la main » contre Fairlearn,
et les propriétés attendues des mitigations. Lancement : pytest -q"""
import numpy as np
import pytest

from src import metrics as M
from src import mitigation as MI
from src.data import load_adult, split, xy


def test_metriques_calcul_manuel():
    # 4 hommes, 4 femmes ; on calcule tout à la main
    y    = np.array([1, 1, 0, 0,   1, 1, 0, 0])
    yhat = np.array([1, 1, 1, 0,   1, 0, 0, 0])
    a    = np.array(["M"] * 4 + ["F"] * 4)
    s = M.summary(y, yhat, a)
    # sélection : M = 3/4, F = 1/4 -> écart 0.5, ratio 1/3
    assert s["dp_diff"] == pytest.approx(0.5)
    assert s["dp_ratio"] == pytest.approx(1 / 3)
    # TPR : M = 2/2, F = 1/2 -> écart 0.5 ; FPR : M = 1/2, F = 0 -> écart 0.5
    assert s["eopp_diff"] == pytest.approx(0.5)
    assert s["eodds_diff"] == pytest.approx(0.5)


def test_reweighing_rend_A_et_Y_independants():
    rng = np.random.default_rng(0)
    a = rng.choice(["F", "M"], 5000, p=[.33, .67])
    y = (rng.random(5000) < np.where(a == "M", .3, .1)).astype(int)
    w = MI.reweighing_weights(y, a)
    # Taux de Y=1 pondéré identique dans chaque groupe = taux global
    for g in ["F", "M"]:
        m = a == g
        assert np.average(y[m], weights=w[m]) == pytest.approx(y.mean(), abs=1e-9)
    # La masse totale est conservée
    assert w.sum() == pytest.approx(len(y))


def test_split_sans_fuite_et_stratifie():
    df = load_adult()
    tr, va, te = split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    for part in (va, te):
        assert part["y"].mean() == pytest.approx(tr["y"].mean(), abs=0.01)
        assert (part["sex"] == "Female").mean() == pytest.approx((tr["sex"] == "Female").mean(), abs=0.01)


@pytest.mark.slow
def test_seuils_parite_reduit_ecart():
    tr, va, te = split(load_adult())
    Xtr, ytr, _ = xy(tr); Xva, yva, Ava = xy(va); Xte, yte, Ate = xy(te)
    base = MI.fit_baseline(Xtr, ytr)
    to = MI.fit_threshold(base, Xva, yva, Ava, "demographic_parity")
    dp_base = M.summary(yte, base.predict(Xte), Ate)["dp_diff"]
    dp_to = M.summary(yte, MI.predict("seuils", to, Xte, Ate), Ate)["dp_diff"]
    assert dp_to < 0.05 < dp_base
