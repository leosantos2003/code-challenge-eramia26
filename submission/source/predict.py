"""Train on final_treino_val.csv and write the submission.

    uv run python predict.py teste.csv submissao.csv
    python predict.py teste.csv            # after pip install -r requirements.txt

Columns: id, prob (P(óbito)), desfecho (1 when prob >= threshold, else 0). The threshold sits
between the N_CURA-th and (N_CURA+1)-th lowest test probabilities, so exactly N_CURA (6) rows
get desfecho 0.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # runs without installing
from eramia import final  # noqa: E402
from eramia.data import TRAIN, load  # noqa: E402


def check_versions():
    """Warn when the installed model libraries differ from requirements.txt: other
    XGBoost versions move probabilities slightly."""
    from importlib.metadata import version

    req = Path(__file__).resolve().parent / "requirements.txt"
    pins = dict(line.split("==") for line in req.read_text().split() if "==" in line)
    for p, want in pins.items():
        if (have := version(p)) != want:
            print(f"WARNING: {p} {have} installed, the solution was built with {want} "
                  f"(pip install -r requirements.txt); probabilities may differ slightly.")


def main(test_path, out_path="submissao.csv"):
    check_versions()
    X_tr, y_tr, _ = load(TRAIN)
    X_te, _, ids = load(test_path, labelled=False)
    # Labels come from the rounded value written to the file, so they always reproduce.
    prob = np.clip(final.fit_predict(X_tr, y_tr, X_te), 0.0, 1.0).round(6)
    k = final.N_CURA
    lo, hi = np.sort(prob)[k - 1:k + 1]
    thr = (lo + hi) / 2 if hi > lo else lo  # a tie at the cut leaves fewer than k
    desfecho = (prob >= thr).astype(int)

    pd.DataFrame({"id": ids, "prob": prob, "desfecho": desfecho}).to_csv(out_path, index=False)

    # Check the file as the organisers will read it.
    sub = pd.read_csv(out_path, dtype={"id": str})
    assert list(sub.columns) == ["id", "prob", "desfecho"] and len(sub) == len(ids)
    assert (sub.id.to_numpy() == ids).all() and sub.id.is_unique and sub.notna().all().all()
    assert sub.prob.between(0, 1).all() and sub.desfecho.isin([0, 1]).all()
    assert ((sub.prob >= thr).astype(int) == sub.desfecho).all()

    n0 = int((desfecho == 0).sum())
    print(f"wrote {out_path}: {len(sub)} rows, threshold {thr:.7g}, "
          f"{n0} predicted cura (desfecho 0), {len(sub) - n0} predicted óbito")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python predict.py teste.csv [submissao.csv]")
    main(*sys.argv[1:])
