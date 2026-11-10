"""Data loading for the ERAMIA-RS 2026 code challenge: the 26 original predictors, unchanged."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "final_treino_val.csv"

ID, TARGET = "ID", "DESFECHO"
CLIN = [f"dadoclin{i}" for i in range(1, 15)]
COMORB = [f"comorbidade{i}" for i in range(1, 8)]
AGE = "sociodemografico3"
NOMINAL = ["sociodemografico4", "sociodemografico5"]
RAW = CLIN + ["sociodemografico1", "sociodemografico2", AGE] + NOMINAL + COMORB


def load(path=TRAIN, labelled=True):
    """Return (X, y, ids); y is None when labelled=False.

    With labelled=False (teste.csv) the target column is ignored whatever it holds.
    """
    # sep=None sniffs "," or ";"; utf-8-sig drops a BOM if the file has one.
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    # The challenge text spells the target "desfecho"; the file uses DESFECHO.
    df = df.rename(columns={c: c.upper() for c in df.columns if c.upper() in (ID, TARGET)})
    X = df[RAW].copy()
    y = None
    if labelled:
        y = df[TARGET].to_numpy()
        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"{path}: {TARGET} must be 0 or 1 in every row")
        y = y.astype(int)
    return X, y, df[ID].astype(str).to_numpy()
