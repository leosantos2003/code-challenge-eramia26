# Code Challenge ERAMIA-RS 2026

Implementação reproduzível de 26 modelos lineares, probabilísticos, baseados em
vizinhança, árvores, *boosting*, SVM, redes neurais e ensemble. A relação completa
e as configurações estão em [documentation.md](docs/documentation.md).

O identificador é excluído do treinamento. As variáveis `sociodemografico4` e
`sociodemografico5`, definidas como nominais no enunciado, recebem codificação
one-hot; as demais recebem imputação numérica. Para regressão logística, SVM e
MLP, as numéricas também são padronizadas. Essas transformações ficam dentro de
cada pipeline, evitando vazamento entre os folds da validação cruzada.

## Preparação

Requer Python 3.10 ou superior. Crie um ambiente virtual e instale as dependências:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r config/requirements.txt
```

## Executar todos os modelos com um comando

Com `data/final_treino_val.csv` no projeto:

```bash
python scripts/run_all.py
```

O comando faz validação cruzada estratificada de 5 folds para os 26 modelos, grava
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

O limiar de cada modelo é escolhido somente pelas probabilidades OOF, primeiro
minimizando LR− e, em caso de empate, maximizando F1. Assim, não há acesso ao
conjunto de teste nem uso das suas classes. AUC-ROC é reportada com valor completo
e arredondado a três casas, como solicitado no regulamento.

## Gerar a submissão quando `data/teste.csv` for liberado

Após comparar `artifacts/metrics.csv`, escolha o modelo e execute, por exemplo:

```bash
python scripts/predict.py \
  --test data/teste.csv \
  --model gradient_boosting \
  --artifacts-dir artifacts \
  --output artifacts/submissions/submission_gradient_boosting.csv
```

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
