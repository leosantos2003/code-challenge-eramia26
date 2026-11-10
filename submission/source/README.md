# ERAMIA-RS 2026 Code Challenge: como gerar a submissão

Equipe 2kWcfuNOykrW: Augusto Mattei Grohmann, Bruno Ardenghi, Leonardo Rocha dos Santos.

Requisitos: Python 3.12 ou mais novo, ou [uv](https://docs.astral.sh/uv/) (que instala o
Python). Não precisa de GPU.

O conjunto de teste está em `data/final_teste.csv`.

Com pip, num ambiente virtual novo. Linux e macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bat
py -m venv .venv
.venv\Scripts\activate
```

Depois, em qualquer sistema:

```bash
python -m pip install -r requirements.txt
python predict.py data/final_teste.csv submissao.csv
```

Com uv:

```bash
uv sync
uv run python predict.py data/final_teste.csv submissao.csv
```

Use as versões de `requirements.txt`: outras versões do XGBoost mudam um pouco as
probabilidades (o script avisa). Mesmo com as mesmas versões, outro sistema operacional
pode mudar as probabilidades em até ~0,02 e trocar um registro perto do limiar: o
`submissao.csv` enviado (gerado em macOS) e uma execução em Linux diferem em um dos 6 registros com cura.

O script treina com `data/final_treino_val.csv`, grava `submissao.csv` com `id`, `prob` e
`desfecho` (1 quando prob ≥ o limiar entre a 6ª e a 7ª menor probabilidade), confere o
formato da seção 7 do regulamento e mostra quantas linhas têm desfecho 0 (esperado: 6).

Descrição da solução: `docs/solucao.md`.
