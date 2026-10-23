#!/usr/bin/env python3
"""Executa todos os modelos, atualiza métricas, gráficos e docs/graficos.md."""

from __future__ import annotations

# O bootstrap inclui a raiz no sys.path quando este script é executado diretamente.
from bootstrap import PROJECT_ROOT  # noqa: F401
from train import main


if __name__ == "__main__":
    main()
