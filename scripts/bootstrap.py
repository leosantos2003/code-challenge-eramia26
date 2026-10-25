"""Disponibiliza a raiz do projeto para os scripts executados diretamente."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Mensagens de bibliotecas (Lightning, TabPFN, avisos de depreciação) escondem o
# progresso; ERAMIA_VERBOSE=1 volta a mostrar tudo.
from src.quiet import quiet_third_party  # noqa: E402

quiet_third_party()
