"""Silencia mensagens de bibliotecas de terceiros durante treino e ajuste.

Lightning (RealMLP, TabM), TabPFN, Optuna e o scikit-learn escrevem dicas,
avisos de depreciação, barras de progresso e linhas como "GPU available" a cada
ajuste de modelo, e escondem o progresso do próprio projeto. ``quiet_third_party``
desliga esses canais uma vez por processo, e ``silenced`` cala a saída padrão
durante um ``fit``/``predict``. Erros continuam aparecendo: exceções não são
afetadas, e ``InconsistentVersionWarning`` (modelo salvo com outra versão do
scikit-learn) segue visível.

Para ver tudo de novo, defina ``ERAMIA_VERBOSE=1``.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import warnings
from collections.abc import Iterator

VERBOSE = os.environ.get("ERAMIA_VERBOSE", "").strip() not in {"", "0"}

NOISY_LOGGERS = (
    "lightning",
    "lightning.pytorch",
    "lightning.fabric",
    "lightning_fabric",
    "pytorch_lightning",
    "tabpfn",
    "tabicl",
    "pytabkit",
    "interpret",
    "stochtree",
    "pysr",
    "torch",
    "xgboost",
    "lightgbm",
    "catboost",
)


def quiet_third_party() -> None:
    """Desliga avisos e logs informativos de bibliotecas (idempotente)."""
    if VERBOSE:
        return
    # Valem também para processos filhos (joblib/loky) e para o tqdm.
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("TQDM_DISABLE", "1")
    warnings.simplefilter("ignore")
    try:
        from sklearn.exceptions import InconsistentVersionWarning

        warnings.simplefilter("default", InconsistentVersionWarning)
    except ImportError:  # pragma: no cover - versões antigas do scikit-learn
        pass
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


@contextlib.contextmanager
def silenced() -> Iterator[None]:
    """Descarta o que for escrito em stdout/stderr pelo Python dentro do bloco.

    Saída de código nativo (C++/Julia) não passa por aqui; os modelos já recebem
    parâmetros de silêncio (``verbose=False``, ``verbosity=0``) para isso.
    """
    if VERBOSE:
        yield
        return
    sink = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            yield
