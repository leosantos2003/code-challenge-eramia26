# Documentação técnica - Code Challenge ERAMIA-RS 2026

Este projeto implementa uma solução reproduzível para o desafio de predição de
óbito em pacientes hospitalizados. São treinados e comparados 26 modelos,
abrangendo os seis sugeridos no regulamento e alternativas lineares,
probabilísticas, de vizinhança, árvores, *boosting*, EBM, *stacking*, regras,
densidade, anomalia e um modelo fundacional tabular.

O objetivo operacional é receber o conjunto de teste sem rótulos e gerar um CSV
com as colunas `id`, `prob` e `desfecho`. `prob` é a probabilidade estimada para
a classe positiva (óbito, classe `1`); `desfecho` é sempre calculado como
`prob >= limiar`.

## Estrutura do projeto

```text
.
├── README.md                   # Guia rápido de execução
├── code_challenge26.pdf        # Enunciado da competição
├── artifacts/                  # Resultados gerados por scripts/train.py
│   ├── metrics.csv
│   ├── feature_spec.json
│   ├── thresholds.json
│   ├── threshold_details.csv
│   ├── oof_<modelo>.csv
│   ├── figures/
│   │   ├── auc_roc_oof.png
│   │   ├── lr_negative.png
│   │   └── f1_score.png
│   └── models/<modelo>.joblib
├── config/
│   └── requirements.txt        # Dependências Python
├── data/
│   └── final_treino_val.csv   # Dados rotulados disponibilizados pela competição
├── docs/
│   ├── documentation.md        # Esta documentação
│   └── graficos.md             # Painel visual gerado automaticamente
├── scripts/
│   ├── run_all.py              # Executa todos os modelos e atualiza os gráficos
│   ├── train.py                # Treina, valida e salva os modelos
│   ├── predict.py              # Produz o CSV de submissão
│   └── generate_charts.py      # Cria os gráficos e substitui docs/graficos.md
├── src/
│   ├── config.py              # Constantes, rótulos e configuração dos gráficos
│   ├── data.py                # Leitura, validação e especificação das colunas
│   ├── preprocessing.py       # Imputação, one-hot encoding e padronização
│   ├── models.py              # Fábrica dos 26 pipelines de ML
│   ├── experimental_models.py # RuleFit-like, densidade e anomalia
│   ├── metrics.py             # AUC-ROC, LR−, F1 e seleção de limiar
│   ├── training.py            # Validação cruzada e ajuste final
│   ├── artifacts.py           # Persistência e leitura dos artefatos
│   └── visualization.py       # Gráficos PNG e atualização de graficos.md
└── ...                         # Diretórios locais de ferramentas do ambiente
```

O diretório `artifacts/` é produzido automaticamente. Ele preserva os modelos e
as decisões de validação necessárias para gerar uma submissão reproduzível.

## Arquitetura modular

O código foi separado por responsabilidade. `data.py` concentra o contrato dos
CSV e impede que detalhes de leitura se espalhem pela aplicação. As
transformações de atributos ficam em `preprocessing.py`, enquanto `models.py`
contém a configuração dos 26 estimadores. Os modelos que precisam adaptar uma
interface não supervisionada a probabilidades ficam em experimental_models.py.
As regras de avaliação e
limiar ficam isoladas em `metrics.py`; `training.py` orquestra os folds sem saber
como os arquivos são gravados; `artifacts.py` centraliza essa persistência.

Os scripts em `scripts/` são interfaces de linha de comando pequenas:
`run_all.py` é o atalho para a execução completa. `train.py` coordena dados,
treinamento, artefatos e gráficos; `predict.py`
apenas carrega o pipeline e cria a submissão; `generate_charts.py` permite
atualizar o painel visual sem executar outro treinamento.

`run_all.py` delega para o mesmo fluxo de `train.py`; a diferença é apenas
ergonômica: sem argumentos, usa `data/final_treino_val.csv`, grava em
`artifacts/` e atualiza `docs/graficos.md`.

## Dados e validações de entrada

O treinamento espera uma coluna de identificação (`ID` ou `id`) e uma coluna de
alvo (`DESFECHO` ou `desfecho`). A leitura não diferencia maiúsculas de
minúsculas nesses dois nomes, pois o arquivo de treino entregue utiliza
maiúsculas e o regulamento descreve a saída em minúsculas.

A identificação é excluída antes do treinamento, pois ela não representa uma
característica clínica. O alvo é validado para conter somente as classes `0` e
`1`. Para predição, o programa rejeita um CSV de teste que traga valores não
vazios de `desfecho`, evitando vazamento de informação.

As colunas de teste precisam corresponder exatamente ao conjunto de preditores
usado no treino. Colunas ausentes ou inesperadas interrompem a execução antes de
uma submissão inválida ser gravada.

## Pré-processamento

As transformações fazem parte de cada pipeline do scikit-learn. Portanto, nos
folds de validação, os parâmetros de imputação, codificação e escala são
calculados apenas nos dados de treinamento daquele fold.

| Grupo de variáveis | Tratamento |
|---|---|
| `sociodemografico4`, `sociodemografico5` | Imputação pela moda e codificação one-hot, pois são nominais. |
| CatBoost e TabICL | Imputação e preservação das categorias como texto, para tratamento nativo. |
| Variáveis binárias e quantitativas | Imputação pela mediana. |
| Regressão logística, SVM e MLP | Padronização das preditoras numéricas após a imputação. |
| Modelos baseados em árvores | Valores numéricos imputados, sem padronização. |

O codificador one-hot ignora níveis categóricos inéditos no teste, em vez de
interromper a submissão. Isso é importante porque o conjunto de teste pode ter
uma categoria que não apareceu no treino.

## Modelos implementados

Todos os modelos usam a mesma semente padrão (`2026`) para que a comparação seja
reproduzível.

| Nome usado na linha de comando | Modelo | Configuração principal |
|---|---|---|
| `dummy_classifier` | Dummy Classifier | Baseline que retorna a prevalência observada da classe. |
| `logistic_regression` | `LogisticRegression` | `C=0.7`, até 2.000 iterações. |
| `logistic_elastic_net` | Regressão logística Elastic Net | `saga`, `l1_ratio=0.5`, até 5.000 iterações. |
| `lda` | Linear Discriminant Analysis | Solucionador `lsqr` com *shrinkage* automático. |
| `qda` | Quadratic Discriminant Analysis | Regularização de covariância `reg_param=0.1`. |
| `bernoulli_nb` | Bernoulli Naive Bayes | Suavização `alpha=1.0`. |
| `knn` | K-Nearest Neighbors | 51 vizinhos, pesos por distância. |
| `decision_tree` | `DecisionTreeClassifier` | Entropia, profundidade máxima 7, pelo menos 20 amostras por folha. |
| `random_forest` | `RandomForestClassifier` | 400 árvores, `max_features=sqrt`, pelo menos 5 amostras por folha. |
| `extra_trees` | `ExtraTreesClassifier` | 500 árvores, `max_features=sqrt`, pelo menos 4 amostras por folha. |
| `gradient_boosting` | `GradientBoostingClassifier` | 250 estimadores, taxa 0,03, profundidade 2, subamostragem 0,85. |
| `rulefit_like` | Ensemble RuleFit-like | Regras de folhas de 120 árvores de boosting e regressão logística L1. |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier` | 300 iterações, taxa 0,04, até 15 folhas. |
| `xgboost` | `XGBClassifier` | 400 árvores rasas, regularização e método `hist`. |
| `lightgbm` | `LGBMClassifier` | 400 árvores, 15 folhas e regularização L2. |
| `catboost` | `CatBoostClassifier` | 400 iterações, tratamento nativo das nominais. |
| `tabicl` | TabICL | Modelo fundacional tabular pré-treinado, quatro visões do conjunto e seleção automática de dispositivo. |
| `svm_rbf` | `SVC` calibrado | Kernel RBF, `C=1.0`, calibração sigmoidal interna de 3 folds para disponibilizar probabilidades. |
| `linear_svm_calibrated` | `LinearSVC` calibrado | `C=0.7`, calibração sigmoidal interna de 3 folds. |
| `mlp` | `MLPClassifier` | Duas camadas ocultas (64, 32), parada antecipada e até 500 iterações. |
| `ebm` | Explainable Boosting Machine | 10 interações, 8 ensembles externos e parada antecipada. |
| `stacking_ensemble` | Stacking | Regressão logística sobre probabilidades de logística, Extra Trees e Hist. Gradient Boosting. |
| `kde_bayes` | KDE Bayesiano | Uma densidade gaussiana por classe, combinada com a prevalência da classe. |
| `gaussian_mixture_bayes` | Mistura Gaussiana Bayesiana | GMM diagonal de até três componentes por classe. |
| `isolation_forest_anomaly` | Isolation Forest calibrado | Ajustado nos sobreviventes e convertido em probabilidade por calibração logística interna. |
| `sgd_one_class_svm_anomaly` | SGD One-Class SVM calibrado | Ajustado nos sobreviventes e convertido em probabilidade por calibração logística interna. |

O Dummy é apenas uma referência mínima: ele ignora os atributos. RuleFit-like,
KDE, mistura gaussiana e os detectores de anomalia são experimentais. Em
particular, os detectores aprendem somente o padrão dos sobreviventes (classe 0)
e usam os rótulos do fold de treino apenas para transformar seu escore em uma
probabilidade comparável; eles não são tratados como modelos clínicos finais sem
validação adicional.

O SVM recebe uma etapa explícita de calibração; assim, `predict_proba` produz
probabilidades apropriadas para AUC-ROC e para o arquivo de submissão.

## Fluxo de treinamento e validação

Execute o treinamento completo com um único comando:

```bash
python scripts/run_all.py
```

O processo executa o seguinte fluxo para cada um dos 26 modelos:

```text
CSV de treino rotulado
        |
        v
Validação estratificada de 5 folds
        |
        +--> pipeline é ajustado em 4 folds
        +--> probabilidades são previstas no fold restante
        |
        v
Probabilidades out-of-fold (OOF)
        |
        +--> cálculo de AUC-ROC
        +--> escolha do limiar por LR− e F1
        |
        v
Modelo final ajustado em 100% dos dados
        |
        v
Pipeline e métricas salvos em artifacts/
        |
        v
Três gráficos e docs/graficos.md atualizados
```

As probabilidades OOF são previsões feitas para linhas que não participaram do
ajuste correspondente. Por isso, elas fornecem uma estimativa mais honesta de
desempenho que avaliar o modelo nos mesmos registros usados para treiná-lo.

## Métricas e escolha do limiar

O projeto reproduz as três métricas definidas no regulamento:

1. **AUC-ROC:** métrica principal, calculada usando as probabilidades OOF.
2. **LR−:** calculada a partir dos rótulos definidos pelo limiar. Quanto menor,
   melhor. Quando a especificidade é zero, recebe valor infinito.
3. **F1-score:** usado depois de LR− como desempate.

Cada modelo tem seu limiar selecionado exclusivamente nas probabilidades OOF:

1. são avaliados os valores únicos de probabilidade como candidatos;
2. escolhe-se o menor LR−;
3. em empate, escolhe-se o maior F1;
4. persistindo o empate, usa-se o maior limiar, uma escolha determinística.

Essa abordagem não utiliza os rótulos do conjunto de teste final. O limiar salvo
em `artifacts/thresholds.json` é reutilizado sem alteração no momento da
submissão.

`artifacts/metrics.csv` contém AUC-ROC completa e arredondada a três casas,
LR−, F1, sensibilidade, especificidade, matriz de confusão e limiar de cada
modelo. A ordenação do arquivo é por AUC-ROC não arredondada, seguida por LR− e
F1; para o ranking oficial, deve-se considerar as faixas de empate especificadas
pela organização.

## Fluxo de predição e submissão

Quando `data/teste.csv` estiver disponível, selecione um dos modelos validados e
execute, por exemplo:

```bash
python scripts/predict.py \
  --test data/teste.csv \
  --model logistic_regression \
  --artifacts-dir artifacts \
  --output artifacts/submissions/submission_logistic_regression.csv
```

O fluxo é:

```text
data/teste.csv sem rótulos
        |
        v
Verificação do identificador e das colunas de predição
        |
        v
Carregamento do pipeline e do limiar salvos
        |
        v
predict_proba -> prob
        |
        v
desfecho = (prob >= limiar)
        |
        v
submission_<modelo>.csv
```

Antes de gravar o arquivo, `predict.py` verifica que todas as probabilidades são
finitas e estão no intervalo de zero a um, que não há valores ausentes e que o
rótulo contém exclusivamente `0` ou `1`.

O arquivo final tem o formato:

```csv
id,prob,desfecho
A608287,0.9234000000,1
A836141,0.4345000000,0
```

## Artefatos gerados

| Arquivo | Conteúdo e finalidade |
|---|---|
| `metrics.csv` | Comparação consolidada dos 26 modelos. |
| `oof_<modelo>.csv` | Probabilidade OOF e classe real usadas na validação. |
| `thresholds.json` | Um limiar reprodutível para cada modelo. |
| `threshold_details.csv` | Métricas de confusão no limiar escolhido. |
| `feature_spec.json` | Colunas e parâmetros de execução usados no treinamento. |
| `models/<modelo>.joblib` | Pipeline final serializado, pronto para gerar predições. |
| `figures/*.png` | Gráficos comparativos de AUC-ROC OOF, LR− e F1. |
| `docs/graficos.md` | Painel Markdown que incorpora os três gráficos atuais. |

## Gráficos comparativos automatizados

Após gravar `metrics.csv`, `run_all.py`/`train.py` chama a rotina de visualização. Ela cria
três gráficos de barras: AUC-ROC OOF (maior é melhor), LR− (menor é melhor) e
F1-score (maior é melhor). Os três gráficos preservam exatamente a mesma ordem
canônica de modelos no eixo x; apenas a altura das barras varia. O melhor valor
de cada métrica é destacado, inclusive em empates.

As imagens são gravadas com nomes estáveis em `artifacts/figures/`. Em seguida,
a rotina substitui integralmente `docs/graficos.md`, que contém as três referências
Markdown para as imagens atuais. Assim, uma nova geração nunca acrescenta um
painel ou links antigos.

Para atualizar apenas a visualização, sem reexecutar os modelos:

```bash
python scripts/generate_charts.py \
  --metrics artifacts/metrics.csv \
  --output-dir artifacts/figures \
  --markdown docs/graficos.md
```

## Dependências e execução reproduzível

O projeto requer Python 3.10 ou superior e as bibliotecas definidas em
`config/requirements.txt`: NumPy, pandas, scikit-learn, joblib, Matplotlib,
CatBoost, XGBoost, LightGBM, InterpretML Core (EBM) e TabICL.

Na primeira execução de TabICL, o pacote obtém automaticamente o checkpoint
pré-treinado. Assim, o comando único precisa de acesso à internet enquanto esse
arquivo ainda não estiver em cache; as execuções posteriores reutilizam o cache.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r config/requirements.txt
python scripts/run_all.py
```

Para repetir exatamente a comparação, mantenha o mesmo arquivo de treinamento,
o número de folds e a semente `2026`. Pode-se usar `--seed` e `--folds` para
experimentos, mas esses parâmetros devem ser registrados ao comparar resultados.
