# Code Challenge ERAMIA-RS 2026

Implementação reproduzível de 38 modelos lineares, probabilísticos, baseados em
vizinhança, árvores, *boosting*, SVM, redes neurais e ensemble. A relação completa
e as configurações estão em [documentation.md](docs/documentation.md).

O identificador é excluído do treinamento. As variáveis `sociodemografico4` e
`sociodemografico5`, definidas como nominais no enunciado, recebem codificação
one-hot por padrão (o ajuste de hiperparâmetros também testa target, ordinal e
nativa, conforme o modelo); as demais recebem imputação numérica. Para regressão logística, SVM e
MLP, as numéricas também são padronizadas. Essas transformações ficam dentro de
cada pipeline, evitando vazamento entre os folds da validação cruzada.

## Preparação

Requer Python 3.11 ou superior. Com [uv](https://docs.astral.sh/uv/), o ambiente
é criado a partir de `pyproject.toml`/`uv.lock` (inclui o Optuna para ajuste de
hiperparâmetros):

```bash
uv sync
uv run python scripts/run_all.py
```

Sem uv, crie um ambiente virtual e instale as dependências de execução:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r config/requirements.txt
python -m pip install --no-deps fasterrisk  # fixa versões antigas sem precisar delas
```

## Executar todos os modelos com um comando

Com `data/final_treino_val.csv` no projeto:

```bash
python scripts/run_all.py
```

O comando faz validação cruzada estratificada de 5 folds para os 38 modelos, grava
as probabilidades *out-of-fold* e então treina a versão final de cada pipeline
usando todos os 6.332 registros. Os resultados comparáveis ficam em
`artifacts/metrics.csv`; os pipelines ficam em `artifacts/models/`.

Ao fim do treinamento, os gráficos de AUC-ROC OOF, LR− e F1 também são gerados
em `artifacts/figures/` e o painel [graficos.md](docs/graficos.md) é substituído
automaticamente para apontar para as imagens mais recentes. Os três gráficos
mantêm a mesma ordem de modelos no eixo x, mesmo que as métricas variem.

Além dos classificadores supervisionados, a comparação contém um baseline
(DummyClassifier), um ensemble de regras estilo RuleFit, TabICL, dois
classificadores por densidade (KDE e mistura gaussiana) e dois detectores de
anomalia calibrados. Na primeira execução, TabICL baixa seu checkpoint
pré-treinado automaticamente; portanto, essa etapa precisa de acesso à internet
e pode instalar/baixar componentes consideravelmente maiores que os demais
modelos.

Parâmetros como `--folds`, `--seed` e `--output-dir` continuam disponíveis:

```bash
python scripts/run_all.py --folds 5 --output-dir artifacts
```

O limiar de cada modelo é escolhido somente pelas probabilidades OOF: o corte
que deixa ~10 dos 1.605 pacientes do teste abaixo dele, como "cura"
(`THRESHOLD_TARGET_CURA` em `src/config.py`). Poucos "cura", todos de risco
mínimo, maximizam a chance de LR− = 0 (ver documentation.md). Assim, não há acesso ao
conjunto de teste nem uso das suas classes. AUC-ROC é reportada com valor completo
e arredondado a três casas, como solicitado no regulamento.

## Ajustar hiperparâmetros com Optuna

Cada modelo tem seus hiperparâmetros e seu espaço de busca em
`src/models/<modelo>.py`. O ajuste maximiza a AUC-ROC média de uma validação
cruzada estratificada:

```bash
uv run python scripts/tune.py --names lightgbm --n-trials 100   # um modelo
uv run python scripts/tune.py --hours 8                         # todos, tempo compartilhado
uv run python scripts/tune.py --show                            # melhores resultados
uv run python scripts/tune.py --n-trials 0 --recheck-top 10     # reavaliar em folds novos
```

Os estudos ficam em `artifacts/tuning/optuna_studies.db` e são retomados na
execução seguinte (`--fresh` recomeça os modelos indicados). Os melhores
parâmetros, junto com a AUC da configuração atual para comparação, vão para
`artifacts/tuning/best_params.json`. `scripts/run_all.py` usa esses parâmetros
quando o ganho reavaliado passa de 0,001 de AUC (`--defaults` volta aos padrões).

Para o desempate por LR−, `scripts/tune_lr.py` ajusta com dois objetivos (AUC e
qualidade do fundo do ranking) ou, com `--objective lr`, maximiza a própria fração
de ensaios com LR− = 0 sob um piso de AUC; `scripts/rehearse_lr.py` ensaia modelos, blends e
regras de limiar como no dia do evento (limiar escolhido em 4.727 linhas, LR−
medida em 1.605); ver documentation.md.

```bash
uv run python scripts/tune_lr.py --names lightgbm --hours 6
uv run python scripts/tune_lr.py --objective lr --names lightgbm --hours 6
uv run python scripts/rehearse_lr.py --models lightgbm catboost --pareto lightgbm --lr-direto lightgbm
```

## Ensembles

```bash
uv run python scripts/ensemble.py                      # compara ~300 combinações
uv run python scripts/ensemble.py --only lightgbm tabpfn_finetuned xgboost --save rule:logit_mean@all   # a submissão
```

Para escolher os membros pelo critério do ranking, `scripts/blend_search.py` combina os
melhores trials de cada membro e confronta cada blend com o atual (faixa de AUC, LR−,
F1), escolhendo numa metade dos pacientes e conferindo na outra.
`scripts/tune_joint.py` ajusta todos os membros num só estudo, pela AUC do blend:

```bash
uv run python scripts/blend_search.py --top 10 --k 10
uv run python scripts/tune_joint.py --hours 8 --recheck-top 10
uv run python scripts/blend_search.py --joint artifacts/tuning/conjunto_lightgbm_tabpfn_finetuned_xgboost.json
uv run python scripts/blend_search.py --top-per lightgbm=60 xgboost=60 tabpfn_finetuned=1 --pareto lightgbm
```

## Gerar a submissão quando `data/teste.csv` for liberado

A submissão escolhida é o ensemble LightGBM + TabPFN ajustado + XGBoost (média dos logits,
~10 "cura"; ver documentation.md):

```bash
uv run python scripts/predict.py --ensemble --test data/teste.csv \
  --artifacts-dir artifacts --output artifacts/submissions/submissao.csv
```

Para um modelo isolado, execute, por exemplo:

```bash
python scripts/predict.py \
  --test data/teste.csv \
  --model gradient_boosting \
  --artifacts-dir artifacts \
  --output artifacts/submissions/submission_gradient_boosting.csv
```

Para o ensemble salvo, troque `--model <nome>` por `--ensemble`.

O CSV resultante tem exatamente as colunas `id`, `prob` e `desfecho`. A decisão é
sempre reconstruída como `prob >= limiar`, e o programa valida probabilidades,
colunas e ausência de valores faltantes antes de gravar a entrega.

## Arquivos de saída relevantes

- `artifacts/metrics.csv`: AUC-ROC, LR−, F1, sensibilidade, especificidade,
  matriz de confusão e limiar de todos os modelos;
- `artifacts/oof_<modelo>.csv`: probabilidades usadas para a avaliação honesta;
- `artifacts/thresholds.json`: limiar de cada modelo;
- `artifacts/models/<modelo>.joblib`: pipeline final serializado;
- `artifacts/submissions/submission_<modelo>.csv`: arquivo enviado à competição.

`data/teste.csv` não acompanha o projeto porque só será disponibilizado durante a
competição. O comando de predição aceita tanto cabeçalhos maiúsculos quanto o
formato minúsculo descrito no regulamento para `id` e `desfecho`.

## Atualizar somente os gráficos

Para gerar novamente os três gráficos a partir de resultados já existentes:

```bash
python scripts/generate_charts.py --metrics artifacts/metrics.csv
```

Esse comando sobrescreve os PNGs em `artifacts/figures/` e todo o conteúdo de
`docs/graficos.md`; portanto, o painel não acumula resultados ou imagens antigas.

## Atribuições

- **TabPFN** (Prior Labs): os modelos `tabpfn` e `tabpfn_finetuned` usam por
  padrão o TabPFN-3.5: *The TABPFN-3.5 Model is licensed by Prior Labs GmbH under
  the TABPFN-3.5 Non-Commercial License.* Exige aceitar a licença uma vez (chave em
  `TABPFN_TOKEN`; ver documentation.md). Com `model_version="v2"`: *Built with
  TabPFN* (Apache 2.0 com atribuição).
  O `tabpfn_finetuned` ajusta esses pesos aos dados de treino: a cópia ajustada é
  uma versão modificada do TabPFN-3.5 e é declarada como tal.
- **RealMLP** e **TabM** via [pytabkit](https://github.com/dholzmueller/pytabkit);
  **TabICL**; encolhimento hierárquico via [imodels](https://github.com/csinva/imodels).
