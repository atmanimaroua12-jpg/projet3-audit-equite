"""Chargement et préparation du jeu de données Adult Income (UCI, 1994).

Tâche : prédire si le revenu annuel d'une personne dépasse 50 000 $ (>50K).
On l'utilise comme proxy d'une décision d'octroi de crédit : prédiction positive
= décision favorable (« crédit accordé »).

Attribut sensible principal : `sex` (Male / Female).
Attribut sensible secondaire (audit seulement) : `race`.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "adult.data"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship",
               "race", "sex", "native_country"]

SEED = 42


def load_adult(path: Path = DATA_PATH) -> pd.DataFrame:
    """Lit le fichier brut UCI et renvoie un DataFrame nettoyé."""
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True)
    # Les valeurs manquantes sont codées « ? » dans le fichier d'origine.
    for col in ["workclass", "occupation", "native_country"]:
        df[col] = df[col].replace("?", "Unknown")
    df["y"] = (df["income"] == ">50K").astype(int)
    # fnlwgt = poids d'échantillonnage du recensement (pas une caractéristique
    # de l'individu) ; education = doublon textuel de education_num.
    return df.drop(columns=["income", "fnlwgt", "education"])


def split(df: pd.DataFrame, seed: int = SEED):
    """Découpage 60 / 20 / 20 stratifié sur (cible, sexe).

    - train : entraînement du modèle
    - val   : réglage des seuils par groupe (ThresholdOptimizer) -> évite de
              régler les seuils sur les données qui ont servi à l'entraînement
    - test  : évaluation finale, jamais utilisé pour décider quoi que ce soit
    """
    strat = df["y"].astype(str) + "_" + df["sex"]
    train, tmp = train_test_split(df, test_size=0.4, stratify=strat, random_state=seed)
    strat_tmp = tmp["y"].astype(str) + "_" + tmp["sex"]
    val, test = train_test_split(tmp, test_size=0.5, stratify=strat_tmp, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame, drop=()):
    """Sépare X (features), y (cible) et A (attribut sensible = sexe)."""
    feats = [c for c in NUMERIC + CATEGORICAL if c not in drop]
    return df[feats], df["y"].to_numpy(), df["sex"].to_numpy()
