# Documentação técnica - Code Challenge ERAMIA-RS 2026

Este projeto implementa uma solução reproduzível para o desafio de predição de
óbito em pacientes hospitalizados. São treinados e comparados 38 modelos,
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
│   ├── tuning/
│   │   ├── best_params.json    # Melhores parâmetros por modelo (scripts/tune.py)
│   │   └── optuna_studies.db   # Estudos Optuna retomáveis (fora do git)
│   ├── figures/
│   │   ├── auc_roc_oof.png
│   │   ├── lr_negative.png
│   │   └── f1_score.png
│   └── models/<modelo>.joblib
├── pyproject.toml              # Projeto e dependências para uv (inclui Optuna)
├── uv.lock                     # Versões travadas pelo uv
├── config/
│   └── requirements.txt        # Dependências de execução para pip
├── data/
│   └── final_treino_val.csv   # Dados rotulados disponibilizados pela competição
├── docs/
│   ├── documentation.md        # Esta documentação
│   └── graficos.md             # Painel visual gerado automaticamente
├── scripts/
│   ├── run_all.py              # Executa todos os modelos e atualiza os gráficos
│   ├── tune.py                 # Ajuste de hiperparâmetros com Optuna
│   ├── tune_lr.py              # Ajuste para LR− (AUC+fundo ou ensaio direto)
│   ├── rehearse_lr.py          # Ensaio de LR−: modelos, blends e regras de limiar
│   ├── train.py                # Treina, valida e salva os modelos
│   ├── predict.py              # Produz o CSV de submissão
│   └── generate_charts.py      # Cria os gráficos e substitui docs/graficos.md
├── src/
│   ├── config.py              # Constantes, rótulos e configuração dos gráficos
│   ├── data.py                # Leitura, validação e especificação das colunas
│   ├── preprocessing.py       # Imputação, one-hot encoding e padronização
│   ├── age_features.py        # Faixas etárias e curva (splines) da idade
│   ├── encodings.py           # Codificações das nominais e opções de ajuste
│   ├── feature_weighting.py   # Pesos aprendidos para modelos de distância
│   ├── uf_features.py         # Atributos opcionais derivados da UF e das comorbidades
│   ├── models/                # Um arquivo por modelo (38) + registro
│   │   ├── __init__.py        # MODELS, make_model, suggest_params
│   │   ├── _common.py         # Pipelines de pré-processamento compartilhados
│   │   ├── _estimators.py     # Adaptadores de densidade e anomalia
│   │   ├── logistic_regression.py
│   │   └── ...                # um <modelo>.py para cada nome de MODEL_NAMES
│   ├── experimental_models.py # Compatibilidade com modelos salvos antigos
│   ├── metrics.py             # AUC-ROC, LR−, F1 e seleção de limiar
│   ├── training.py            # Validação cruzada e ajuste final
│   ├── tuning.py              # Estudos Optuna, poda e agendador adaptativo
│   ├── lr_tuning.py           # Estudos com dois objetivos e fronteira de Pareto
│   ├── artifacts.py           # Persistência e leitura dos artefatos
│   └── visualization.py       # Gráficos PNG e atualização de graficos.md
└── ...                         # Diretórios locais de ferramentas do ambiente
```

O diretório `artifacts/` é produzido automaticamente. Ele preserva os modelos e
as decisões de validação necessárias para gerar uma submissão reproduzível.

## Arquitetura modular

O código foi separado por responsabilidade. `data.py` concentra o contrato dos
CSV e impede que detalhes de leitura se espalhem pela aplicação. As
transformações de atributos ficam em `preprocessing.py`, enquanto `src/models/`
tem um arquivo por estimador. Cada `src/models/<modelo>.py` define:

- `build_<modelo>(spec, random_state, **hiperparâmetros)`: monta o pipeline com o
  pré-processamento; os valores padrão dos argumentos são a configuração atual,
  descrita na tabela abaixo;
- `suggest_<modelo>_params(trial)`: o espaço de busca do Optuna para esses
  hiperparâmetros, devolvendo um `dict` aceito por `build_<modelo>`.

`src/models/__init__.py` registra os 38 modelos em `MODELS` e expõe
`make_model(nome, spec, random_state, **params)` e `suggest_params(nome, trial)`.
Um ajuste com Optuna fica, por exemplo:

```python
params = suggest_params("lightgbm", trial)
model = make_model("lightgbm", spec, random_state=seed, **params)
```

Os adaptadores que convertem densidades e detectores de anomalia em
probabilidades ficam em `src/models/_estimators.py`; o RuleFit-like fica no
próprio arquivo. `src/experimental_models.py` apenas reexporta essas classes para
que os modelos salvos antes desta organização continuem carregando.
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

A fonte provável dos dados (SINAN, casos graves de dengue internados) e o significado
inferido de cada variável estão em [fonte_dos_dados.md](fonte_dos_dados.md),
com o grau de confiança e os limites de uso impostos pelo regulamento.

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
| `sociodemografico4`, `sociodemografico5` | Imputação pela moda e codificação one-hot (padrão), pois são nominais; ver "Codificação das nominais". |
| CatBoost e TabICL | Imputação e preservação das categorias como texto, para tratamento nativo. |
| Variáveis binárias e quantitativas | Imputação pela mediana. |
| Regressão logística, SVM e MLP | Padronização das preditoras numéricas após a imputação. |
| Modelos baseados em árvores | Valores numéricos imputados, sem padronização. |

O codificador one-hot ignora níveis categóricos inéditos no teste, em vez de
interromper a submissão. Isso é importante porque o conjunto de teste pode ter
uma categoria que não apareceu no treino.

### Codificação das nominais

A codificação das nominais é um hiperparâmetro (`categorical_encoding`) de cada
modelo, definido em `src/encodings.py`. O padrão continua `"one_hot"`; as demais
opções só existem nos modelos para os quais fazem sentido:

| Codificação | O que faz | Modelos |
|---|---|---|
| `one_hot` | Uma coluna 0/1 por categoria | Todos (único para Bernoulli NB) |
| `target` | Proporção de óbitos da categoria, suavizada (`target_smooth`), com validação cruzada interna para não vazar o rótulo da própria linha | Todos, exceto Bernoulli NB |
| `ordinal` | Um inteiro arbitrário por categoria | Modelos de árvores (incluindo RuleFit, EBM e Isolation Forest) |
| `native` | Inteiros declarados como categóricos ao estimador, que agrupa as categorias a cada divisão | Hist. Gradient Boosting, LightGBM e XGBoost |

CatBoost e TabICL continuam com o tratamento nativo próprio. No stacking, a
codificação vale para os três modelos de base. Categorias inéditas no teste
são ignoradas (`one_hot`), viram −1 (`ordinal`), ausente (`native`) ou a média
geral (`target`).

Com os hiperparâmetros padrão e validação cruzada repetida (5 folds × 5
repetições), `native` melhorou LightGBM (+0,002 de AUC) e XGBoost (+0,001), e
`target` melhorou KNN (+0,006), em que as dezenas de colunas one-hot dominavam
as distâncias. Nos demais modelos testados, as diferenças ficaram dentro do ruído.

### Atributos derivados da idade (opcionais)

A mortalidade tem forma de U na idade: cerca de 37% até 1 ano, 24% entre 5 e 11
anos, subindo até perto de 90% acima dos 90. `src/age_features.py` oferece
`age_feature`:

| `age_feature` | O que acrescenta |
|---|---|
| `"none"` (padrão) | nada; só a idade como número |
| `"faixas"` | `faixa_etaria`, nominal com 12 faixas (≤1, 2–4, 5–11, 12–17, 18–29, 30–39, …, 80–89, 90+) |
| `"spline"` | 9 colunas de B-splines cúbicas da idade, com nós fixos em 0, 5, 18, 40, 60, 80 e 102 anos |

A opção só existe nos modelos lineares, de distância, de densidade, na MLP e
(apenas `faixas`) no Bernoulli NB, que lê toda entrada como 0/1 e não enxergava a
idade. Com os padrões e validação cruzada repetida (5 × 5), a curva melhorou KNN
(+0,020 de AUC), MLP (+0,005) e logística (+0,003), e as faixas melhoraram o
Bernoulli NB (+0,034). Nos modelos de árvores, ambas pioraram a AUC, pois as
árvores já dividem a idade onde precisam; por isso não recebem a opção. Interações
(idade × comorbidade, idade × sexo) e contagens de comorbidades ou sinais clínicos
também foram testadas e não ajudaram.

### Pesos de atributos para modelos de distância (opcional)

KNN, KDE e mistura gaussiana tratam todas as colunas padronizadas como igualmente
importantes. Com `feature_weighting="coef"` (`src/feature_weighting.py`), um passo
após o pré-processamento ajusta, só no treino, uma regressão logística com
regularização `weighting_C` e multiplica cada coluna pelo valor absoluto do seu
coeficiente (normalizado para média 1). Em validação cruzada repetida (5 × 2):

| Modelo | AUC sem pesos | Com pesos (`weighting_C = 1`) |
|---|---|---|
| KDE | 0,630 | 0,725 (+0,095) |
| Mistura gaussiana | 0,594 | 0,663 (+0,069) |
| KNN | 0,699 | 0,720 (+0,021) |

No SVM RBF não houve ganho (a largura do kernel já é ajustada), e NCA ficou
abaixo dos pesos com custo cem vezes maior; nenhum dos dois foi adotado. No KNN,
pesos e a curva da idade não se somam: os pesos já dão à idade a importância dela.

### Atributos derivados da UF (opcionais)

`src/uf_features.py` pode acrescentar ao pipeline atributos calculados a partir
de `sociodemografico4`. O enunciado não nomeia as UFs; a EDA inferiu que os
códigos 1–27 seguem as siglas em ordem alfabética (1 AC … 27 TO), e os valores
dependem dessa inferência.

| `uf_feature` | Coluna acrescentada | Fonte |
|---|---|---|
| `"none"` (padrão) | nenhuma | — |
| `"regiao"` | `regiao_uf`, nominal (one-hot) | Divisão regional do IBGE |
| `"expectativa_vida"` | `expectativa_vida_uf`, numérica | Expectativa de vida ao nascer, IBGE, 2022 |
| `"regiao+expectativa_vida"` | as duas | — |
| `"comorbidades"` | 4 combinações de comorbidades, numéricas (abaixo) | Significado das colunas |

As partes podem vir juntas, separadas por "+", na ordem `regiao`,
`expectativa_vida`, `comorbidades` (ex.: `"regiao+comorbidades"`). No Optuna,
cada parte é um liga/desliga independente (`uf_regiao`, `uf_expectativa_vida` e
`comorbidades`), combinados no valor de `uf_feature`. O nome `uf_feature` ficou
por histórico: é o gancho de atributos derivados que já chega a todos os modelos.
Estudos criados antes de `comorbidades` existir continuam válidos: nos trials
antigos o parâmetro está ausente, o que equivale a desligado.

**Combinações de comorbidades.** As colunas `comorbidade*` correspondem ao
formulário de notificação de dengue do SINAN (ver `docs/fonte_dos_dados.md`):
1 hematológica, 2 autoimune, 3 ácido-péptica, 4 hepatopatia, 5 hipertensão,
6 diabetes, 7 renal crônica.

| Coluna | Definição |
|---|---|
| `comorb_metabolico` | hipertensão + diabetes + renal (0 a 3) |
| `comorb_cardiorrenal` | hipertensão e renal |
| `comorb_imuno_hemato` | hematológica ou autoimune |
| `comorb_hepato_gastro` | ácido-péptica ou hepatopatia |

Em folds não usados no ajuste (5 × 3), com os parâmetros ajustados, o ganho de
AUC foi pequeno e consistente: CatBoost +0,0007 (melhor em 11 de 15 folds),
logística +0,0006, LightGBM +0,0003. No ensaio de LR− (abaixo), a LR− mediana do
CatBoost caiu de 0,177 para 0,157; a do LightGBM não mudou. Outras ideias da
mesma família não ajudaram e ficaram de fora: contagens de sintomas, definição de
caso suspeito, quadros diferenciais (chikungunya, zika, meningite), grupo de
risco, regras de "diagnóstico" combinando sinais e comorbidades, classes latentes
(mistura de Bernoulli) e restrições monotônicas em idade e comorbidades.

Como cada atributo é função fixa da UF, ele não acrescenta informação: só
permite que as árvores agrupem UFs semelhantes numa divisão. Em validação
cruzada repetida (5 folds × 5 repetições), o ganho foi de cerca de 0,001 a 0,002
de AUC (medido em Hist. Gradient Boosting e LightGBM), abaixo da faixa de
empate de 0,010. Por isso `uf_feature` é um hiperparâmetro de todos os modelos
ajustáveis (o Dummy fica de fora), com padrão `"none"`, e a escolha fica com o
ajuste de hiperparâmetros, modelo a modelo. No CatBoost, `regiao_uf` entra como
nominal nativa; no stacking, a opção vale para os três modelos de base. Um código
de UF desconhecido vira ausente e é imputado, sem interromper a predição.

## Modelos implementados

Todos os modelos usam a mesma semente padrão (`2026`) para que a comparação seja
reproduzível.

| Nome usado na linha de comando | Modelo | Configuração principal |
|---|---|---|
| `dummy_classifier` | Dummy Classifier | Baseline que retorna a prevalência observada da classe. |
| `logistic_regression` | `LogisticRegression` | `C=0.7`, até 2.000 iterações. |
| `logistic_elastic_net` | Regressão logística Elastic Net | `saga`, `l1_ratio=0.5`, até 5.000 iterações. |
| `logistic_random_intercept` | Logística com intercepto aleatório por UF | Bloco one-hot da UF multiplicado por `state_scale=0.5` antes de uma logística L2 (`C=0.7`): estimativa MAP de um modelo misto, que aproxima as UFs pequenas da média geral. |
| `risk_score` | Escore de risco clínico (FasterRisk) | Até 10 itens binários (sinais, comorbidades, limiares de idade, região, raça) com pontos inteiros de −5 a 5; `score_card()` mostra a tabela. |
| `symbolic_regression` | Regressão simbólica (PySR) | Busca evolutiva de uma fórmula `f(x)` com perda logística; probabilidade = sigmoide de `f`; numéricas padronizadas, nominais por target encoding. |
| `lda` | Linear Discriminant Analysis | Solucionador `lsqr` com *shrinkage* automático. |
| `qda` | Quadratic Discriminant Analysis | Regularização de covariância `reg_param=0.1`. |
| `bernoulli_nb` | Bernoulli Naive Bayes | Suavização `alpha=1.0`. |
| `aode` | AODE (Averaged One-Dependence Estimators) | Média de modelos em que cada atributo é "pai" dos demais; idade em 12 faixas, suavização `alpha=1`, pais com pelo menos 30 ocorrências. Implementação própria. |
| `knn` | K-Nearest Neighbors | 51 vizinhos, pesos por distância. |
| `decision_tree` | `DecisionTreeClassifier` | Entropia, profundidade máxima 7, pelo menos 20 amostras por folha. |
| `hs_decision_tree` | Árvore com encolhimento hierárquico (`imodels`) | Mesma árvore (entropia, profundidade 7, 20 por folha) com predições dos nós puxadas para as dos ancestrais (`reg_param=50`). |
| `random_forest` | `RandomForestClassifier` | 400 árvores, `max_features=sqrt`, pelo menos 5 amostras por folha. |
| `hs_random_forest` | Random Forest com encolhimento hierárquico (`imodels`) | 400 árvores, 2 amostras por folha, `reg_param=10`. |
| `extra_trees` | `ExtraTreesClassifier` | 500 árvores, `max_features=sqrt`, pelo menos 4 amostras por folha. |
| `gradient_boosting` | `GradientBoostingClassifier` | 250 estimadores, taxa 0,03, profundidade 2, subamostragem 0,85. |
| `rulefit_like` | Ensemble RuleFit-like | Regras de folhas de 120 árvores de boosting e regressão logística L1. |
| `figs` | FIGS (`imodels`) | Soma de poucas árvores rasas crescidas juntas, até 20 divisões no total. |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier` | 300 iterações, taxa 0,04, até 15 folhas. |
| `xgboost` | `XGBClassifier` | 400 árvores rasas, regularização e método `hist`. Com `objective="pairwise"`, treina como ranqueador (perda logística par a par sobre todos os pacientes), um substituto direto da AUC. |
| `lightgbm` | `LGBMClassifier` | 400 árvores, 15 folhas e regularização L2. |
| `catboost` | `CatBoostClassifier` | 400 iterações, tratamento nativo das nominais. |
| `bart` | BART (`stochtree`) | 200 árvores com prior bayesiano de profundidade (`alpha=0.95`, `beta=2`), 10 iterações GFR e 100 amostras MCMC, ligação probit. |
| `tabicl` | TabICL | Modelo fundacional tabular pré-treinado, quatro visões do conjunto e seleção automática de dispositivo. |
| `tabpfn` | TabPFN | Modelo fundacional pré-treinado; pesos v3.5 (licença não comercial, exige `TABPFN_TOKEN`) por padrão, 8 visões, nominais declaradas; GPU quando disponível. |
| `tabpfn_finetuned` | TabPFN com ajuste fino (`tabpfn.finetuning`) | Pesos v3.5 ajustados no treino de cada fold (AdamW, taxa 1e-4, até 30 épocas, parada antecipada pela AUC numa validação interna de 10%); GPU. Em 5 folds não superou o TabPFN sem ajuste (+0,0003 com 1e-4; taxas maiores pioraram). |
| `realmlp` | RealMLP (`pytabkit`) | MLP com embeddings periódicos e padrões "TD" meta-aprendidos; GPU quando disponível. |
| `tabm` | TabM (`pytabkit`) | Ensemble eficiente de MLPs (BatchEnsemble) com padrões da biblioteca; GPU quando disponível. |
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

**Licença do TabPFN.** O padrão é o TabPFN-3.5: em 5 folds, AUC 0,7379 contra
0,7361 do TabPFN-2 (+0,0019 ± 0,0009, melhor nos 5 folds). Os pesos têm licença
não comercial, que permite "academic research" e "internal benchmarking" (§1(c)
da licença do TabPFN-3.5), e exigem aceitar a licença uma vez. No Windows, o
login pelo navegador do pacote falha (`select()` no console), então:

1. aceite a licença em https://ux.priorlabs.ai/account/licenses e copie a chave
   de API da conta;
2. grave-a para o usuário: `[Environment]::SetEnvironmentVariable("TABPFN_TOKEN", "<chave>", "User")`;
3. abra um terminal novo (os terminais do VS Code só veem a variável depois de
   reiniciar o VS Code) e rode qualquer ajuste do TabPFN uma vez; a chave fica em
   cache em `~/.cache/tabpfn/auth_token` e a variável deixa de ser necessária.

Atribuição exigida: "The TABPFN-3.5 Model is licensed by Prior Labs GmbH under
the TABPFN-3.5 Non-Commercial License." Sem a licença, use
`model_version="v2"` (Apache 2.0 com atribuição, sem login).

**AUC como objetivo (XGBoost).** Todos os modelos minimizam a log-loss e só
indiretamente ordenam bem; a AUC é a fração de pares óbito × cura ordenados
corretamente. Com `objective="pairwise"`, o XGBoost treina um ranqueador
(`rank:pairwise`, pares sorteados na lista toda) com todos os pacientes num único
grupo. Como o gradiente é normalizado pelo grupo, a hessiana por paciente é
minúscula e o `min_child_weight` usual (10) impede qualquer divisão; por isso esse
modo usa `pairwise_min_child_weight` (padrão 0,001). Com os demais padrões, a AUC
ficou 0,002 abaixo da log-loss; a escolha fica com o ajuste. O LightGBM não recebe
a opção: seus ranqueadores otimizam NDCG, que privilegia o topo da lista, e não a
AUC.

**Regressão simbólica e escore de risco.** O PySR roda em Julia, instalada
automaticamente pelo `juliacall` na primeira execução (cerca de 1,5 minuto). O
`fasterrisk` 0.1.10 fixa versões antigas (scikit-learn 1.2, numpy < 2, pandas
1.5) sem precisar delas; `pyproject.toml` substitui essas exigências pelas faixas
do projeto (`[tool.uv] override-dependencies`), e `src/models/risk_score.py`
corrige em tempo de execução a única chamada incompatível com numpy 2
(`tostring` → `tobytes`).

**GPU.** TabPFN, TabICL, RealMLP e TabM usam a GPU NVIDIA quando o PyTorch a
detecta. `pyproject.toml` instala o PyTorch com CUDA 13.2, que também funciona
em CPU, só que mais devagar (RealMLP e TabPFN principalmente).

### Ensembles de segundo nível

`scripts/ensemble.py` combina as probabilidades OOF de todos os modelos com AUC
OOF de pelo menos 0,70 (`--min-auc`). Os combinadores estão em
`src/ensembles.py`; cada um é aplicado aos `k` melhores modelos (`k` = 2, 3, 5,
8, 12 ou todos), escolhidos pela AUC no treino de cada fold:

- **Regras fixas:** médias aritmética, de log-odds, geométrica, harmônica,
  mediana, máximo, mínimo, produto, OU probabilístico, média de postos e de
  escores normais dos postos, produto e soma de Einstein, t-norma e t-conorma de
  Łukasiewicz, e médias ponderadas linha a linha pela confiança (|p − 0,5|) ou
  pela entropia, em probabilidade e em log-odds.
- **Fusão bayesiana ingênua:** soma dos log-odds menos (k − 1) vezes o log-odds
  da prevalência (evidências independentes).
- **Médias ponderadas com pesos aprendidos:** por log-loss (espaços de
  probabilidade, log-odds, log e postos), proporcionais a AUC − 0,5, e
  Bates–Granger (variância inversa dos erros e mínima variância com covariância).
- **OWA** (média ponderada pela ordem, `orness` escolhido no treino) e **média
  após recalibração isotônica** de cada modelo.
- **Seleção de Caruana** (adição gulosa com reposição maximizando a AUC), simples
  e com 20 sorteios de metade dos modelos ("bagged"), em probabilidade, log-odds
  e postos; **hill climbing com pesos negativos** em postos.
- **Stacking:** logística (log-odds e postos), logística L1, logística com
  coeficientes não negativos, Gaussian NB, KNN (k = 25), Random Forest,
  Hist. Gradient Boosting e LightGBM sobre as probabilidades.

A validação é uma segunda validação cruzada repetida (5 × 3, semente 11) sobre as
linhas OOF: pesos, escolha dos modelos e meta-modelos nunca veem as linhas em que
são avaliados. Há um otimismo residual comum a todos os combinadores (os
hiperparâmetros dos modelos de base foram ajustados nestas mesmas linhas), então
a comparação entre combinadores é justa, mas a AUC absoluta é um pouco otimista.
O resultado vai para `artifacts/ensembles/ensembles.csv`, com uma linha
`single:<modelo>` por modelo de base como referência.

```bash
uv run python scripts/ensemble.py                            # avalia todos
uv run python scripts/ensemble.py --only lightgbm tabpfn_finetuned xgboost --save rule:logit_mean@all
uv run python scripts/predict.py --ensemble --test data/teste.csv
```

`--save` ajusta o combinador em todas as linhas OOF e grava
`artifacts/models/ensemble.joblib` e o resumo `artifacts/ensemble.json`. O limiar
vem das previsões de segundo nível (validadas), pela mesma regra dos modelos.
Combinadores em postos calculam os postos dentro do próprio conjunto de teste.

**Submissão escolhida:** média dos logits do LightGBM, do TabPFN ajustado e do
XGBoost (trial 3657; `rule:logit_mean`), com limiar 0,1530 (~10 "cura"; 39 das 6.332
linhas OOF ficam abaixo dele, 1 com óbito). Ver "Busca de blend" abaixo.

**Terceiro membro.** Random Forest e EBM, reajustados (AUC reavaliada 0,7383 e
0,7379, no nível do TabPFN ajustado), foram ensaiados como terceiro membro, com
10 repetições OOF e 200 divisões por repetição. Critério fixado antes: a AUC do
blend não cai e o novo blend vence o atual em confronto direto (menor LR−, depois
maior F1) na maioria das repetições.

| Candidato | AUC OOF | Confronto com o blend atual, ~6 / ~8 / ~10 "cura" |
|---|---|---|
| + EBM | 0,7399 | 52% / 50% / 43% (repetições vencidas: 6/10, 5/10, 2/10) |
| + Random Forest | 0,7397 | 44% / 46% / 42% |
| Só o LightGBM | 0,7390 | 53% / 46% / 41% |
| LightGBM + TabPFN ajustado | 0,7394 | — |

Nenhum passa do ruído. Acrescentar o XGBoost então atual (trial 216) também empata:
48,5% (5 de 10 repetições), pela regra do regulamento.

**Busca de blend** (`scripts/blend_search.py`). Dez candidatos por membro (os
parâmetros atuais e os melhores trials reavaliados de cada estudo), 999 blends,
cada um confrontado com LightGBM + TabPFN ajustado + XGBoost (trial 216) pela chave
completa do ranking (AUC empata até 0,010 de diferença, depois menor LR−, depois maior
F1), ~10 "cura", 10 repetições OOF e 200 testes de 1.605 linhas por repetição. Escolha nos testes tirados da metade A dos pacientes, conferência na
metade B; critério fixado antes: vencer em pelo menos 7 das 10 repetições na
metade B. Nove dos dez melhores em A passaram, todos trocando o XGBoost pelo trial
3657 ou 1341, e nenhum trocando o TabPFN ajustado. Adotou-se a troca mínima, só o
XGBoost (trial 3657; o LightGBM t328 do primeiro colocado não acrescentava nada).
Essa busca usou faixas fixas de AUC (0,740–0,749), um erro já corrigido em
`src/blend_eval.py`, que mudava o resultado em ~9% dos sorteios; a tabela abaixo já
usa a regra correta:

| Confronto (vitória %, repetições) | ~6 | ~8 | ~10 | ~12 "cura" |
|---|---|---|---|---|
| contra XGBoost t216, metade B | 54% (6/4) | 54% (6/4) | 65% (8/2) | 74% (10/0) |
| contra LightGBM + TabPFN, todas as linhas | 58% (8/2) | 60% (7/3) | 61% (8/2) | 64% (7/3) |

A AUC OOF não muda (0,7399 contra 0,7401 e 0,7394); o ganho está no fundo do
ranking. O XGBoost escolhido tem AUC isolada menor (reavaliada 0,7378 contra 0,7387
do trial 216): o que conta é como ele se combina com os outros dois. Em quatro sementes
não usadas na escolha, ele segue vencendo o trial 216 (59–65%, 7 a 9 de 10 repetições),
com LR− = 0 em 51–57% dos ensaios, contra 41–45%; espere ~54%, não os 58% da semente
escolhida.

## Fluxo de treinamento e validação

Execute o treinamento completo com um único comando:

```bash
python scripts/run_all.py
```

O processo executa o seguinte fluxo para cada um dos 38 modelos:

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

Cada modelo tem seu limiar selecionado exclusivamente nas probabilidades OOF
(`THRESHOLD_RULE = "cura"` em `src/config.py`): o limiar é o corte que deixa
abaixo dele a fração `THRESHOLD_TARGET_CURA / TEST_SIZE` = 10 / 1.605 das linhas
OOF, ou seja, ~10 pacientes "cura" esperados no teste. Entre os cortes possíveis
(valores distintos de probabilidade), vale o de contagem mais próxima do alvo,
com pelo menos uma linha abaixo, para modelos com muitos empates. O limiar fica
fixo antes de o teste existir, como pede o regulamento (§3: o conjunto de
treinamento é usado para "a escolha dos parâmetros e do limiar de decisão").

**Por que poucos "cura".** A LR− é (1 − sensibilidade) / especificidade: vale 0
quando nenhum óbito é chamado de "cura" e é infinita quando nenhum sobrevivente
é. Como o desempate do ranking é a menor LR−, compensa chamar de "cura" só os
poucos pacientes de menor risco, onde a chance de haver um óbito é mínima. No
ensaio de LR− (`scripts/rehearse_lr.py`: limiar escolhido em 4.727 linhas, LR−
medida em 1.605, 600 ensaios por combinação), a fração de ensaios com LR− = 0 foi:

| Modelo | Regra anterior (~18–23 "cura") | ~12 "cura" | ~8 "cura" | ~6 "cura" |
|---|---|---|---|---|
| TabPFN ajustado | 21% | 50% | 62% | 70% |
| Regressão logística | 22% | 43% | 57% | 75% |
| LightGBM | 11% | 28% | 50% | 68% |
| LightGBM + XGBoost | 7% | 20% | 48% | 66% |
| Os 4 ajustados | 8% | 23% | 43% | 63% |
| XGBoost | 5% | 19% | 43% | 59% |
| CatBoost | 2% | 10% | 22% | 36% |

Com ~8 "cura", a LR− ficou infinita em 0–0,3% dos ensaios; com ~6, em 0,3–0,8%.
A ideia de mirar poucos "cura" com um corte fixo vem do relatório de outro
integrante da equipe, que chegou a LR− = 0 em 60% dos seus ensaios com ~8.

**Por que ~10, e não ~6.** A fração de LR− = 0 não é o critério: quando duas
equipes têm LR− = 0, vence o maior F1, isto é, quem tem mais "cura" corretos. Com
10 repetições OOF e 200 divisões cada, o blend LightGBM + TabPFN ajustado, a escolha
de então, foi confrontado com rivais (XGBoost, TabPFN ajustado e LightGBM + XGBoost, com ~6, 8, 12 e 20 "cura"):

| Alvo | Vitória média | Pior repetição | LR− = 0 | LR− infinita |
|---|---|---|---|---|
| ~6 | 57% | 43% | 69% | 0,35% |
| ~8 | 60% | 50% | 53% | 0,05% |
| ~10 | 63% | 42% | 46% | 0,05% |
| ~12 | 62% | 35% | 37% | 0,05% |

Contra um blend LightGBM + XGBoost com ~8 "cura" (a receita desse relatório, aqui com
os nossos modelos), esse blend perde com ~6 (43%, 2 de 10 repetições), empata com ~8
(51%) e vence com ~10 (59%, 8 de 10). O blend atual, com o XGBoost trial 3657 e ~10
"cura", vence a mesma receita em 67% (9 de 10). Além disso, o teste provavelmente é de
um ano posterior, com pacientes de risco maior; o mesmo relatório mediu que um limiar
fixo treinado em anos anteriores deixa bem menos "cura" no ano seguinte (~8 viraram ~2, com LR− infinita
em 17% dos ensaios). Mirar ~10 deixa margem para essa queda.

**Regra anterior** (`THRESHOLD_RULE = "lr"`, ainda disponível): menor LR− OOF
entre os limiares com especificidade de pelo menos 2%
(`THRESHOLD_MIN_SPECIFICITY`), depois maior F1 e, persistindo o empate, o maior
limiar. Sem o piso, o menor LR− OOF caía em especificidade de 0,04% a 1,2%, e a
LR− no teste ficava infinita em até 1,75% das simulações; com o piso, nenhum
caso infinito, mas ~20 "cura" por teste e LR− = 0 raramente.

Essa abordagem não utiliza os rótulos do conjunto de teste final. O limiar salvo
em `artifacts/thresholds.json` é reutilizado sem alteração no momento da
submissão.

`artifacts/metrics.csv` contém AUC-ROC completa e arredondada a três casas,
LR−, F1, sensibilidade, especificidade, matriz de confusão e limiar de cada
modelo. A ordenação do arquivo é por AUC-ROC não arredondada, seguida por LR− e
F1; para o ranking oficial, deve-se considerar as faixas de empate especificadas
pela organização.

## Ajuste de hiperparâmetros

`scripts/tune.py` usa o Optuna (amostrador TPE), com um estudo por modelo. Cada
trial sorteia hiperparâmetros com `suggest_<modelo>_params`, monta o pipeline
com `make_model` e é pontuado pela AUC-ROC média de uma validação cruzada
estratificada (`--folds`, padrão 5; `--repeats` para repeti-la).

- **Folds próprios:** a partição usa `--cv-seed` (padrão 42), diferente da
  semente 2026 de `train.py`. Os dados continuam os mesmos, então a AUC do
  melhor trial é otimista; a comparação válida é rodar `run_all.py` com os
  parâmetros escolhidos.
- **Atributo da UF e codificação:** todos os modelos ajustáveis incluem
  `uf_feature` no espaço de busca, como três liga/desliga (`uf_regiao`,
  `uf_expectativa_vida` e `comorbidades`); os
  modelos não baseados em árvores incluem também `age_feature`; e,
  exceto CatBoost e TabICL, `categorical_encoding` entre as codificações
  permitidas para o modelo (com `target_smooth` quando a escolhida é `target`).
- **Baseline:** cada estudo avalia uma vez a configuração atual (os padrões de
  `build_<modelo>`), e os resultados mostram o ganho sobre ela.
- **Amostrador:** TPE multivariado e agrupado (`multivariate=True, group=True`),
  que modela a dependência entre hiperparâmetros (taxa de aprendizado × número
  de árvores) e trata os ramos condicionais (DART, lossguide, tipo de bootstrap)
  como subespaços próprios; os 20 primeiros trials são aleatórios.
- **Poda:** a partir do 2º fold, um trial cuja média parcial fique entre os 25%
  piores dos anteriores no mesmo fold é interrompido (`--no-prune` desliga). A
  poda pela mediana foi trocada porque, perto do ótimo, a média de dois folds
  (desvio de ~0,03 entre folds) não separa configurações que diferem ~0,002.
- **Falhas:** um trial que falha (erro do CatBoost ou do XGBoost, falta de
  memória na GPU) é marcado como FAIL e o ajuste continua, nos dois modos.
- **Repetições:** o padrão é 5 folds × 1. Numa rodada final, `--repeats 2`
  reduz pela metade o ruído do que o TPE otimiza, ao dobro do custo.
- **Retomada:** os estudos ficam em `artifacts/tuning/optuna_studies.db`
  (fora do git). Rodar de novo continua de onde parou; um trial interrompido
  com Ctrl+C é repetido primeiro. Um estudo guarda folds, repetições e sementes,
  e recusa ser retomado com valores diferentes; use `--study-suffix` para um
  estudo separado ou `--fresh` para recomeçar os modelos indicados.
- **Dois modos:** `--n-trials N` ajusta cada modelo em sequência; `--hours H`
  divide H horas entre todos. Depois de um aquecimento em que cada modelo
  roda por `--warmup-seconds`, o próximo trial vai sempre para o modelo de
  maior prioridade: ganho recente da melhor AUC por segundo de trial, com
  decaimento para modelos estagnados (só depois dos 20 trials aleatórios do
  TPE). Um piso pequeno de ganho entra antes da divisão pelo custo, então entre
  modelos estagnados os baratos recebem proporcionalmente mais trials; antes, o
  piso empatava todos por trial, e o DART do XGBoost (~17 min por trial) ficou
  com quase toda a noite enquanto o LightGBM (0,2 s) teve 23 trials.
- **XGBoost:** o objetivo de ranking (`pairwise`) saiu da busca (melhor 0,732
  contra 0,738 do binário) e o DART também, por ora: seu custo cresce com o
  quadrado do número de árvores (20-40 min por trial com 1.000+ árvores). Ambos
  continuam disponíveis em `build_xgboost`; o melhor trial atual (DART, 1.091
  árvores) segue no estudo e concorre na reavaliação.
- **Saída limpa:** `scripts/bootstrap.py` chama `src/quiet.py`, que silencia
  logs e avisos de Lightning, TabPFN e outras bibliotecas; ajustes e
  treinamentos rodam dentro de `silenced()`. `ERAMIA_VERBOSE=1` mostra tudo.
- **Pesos de atributos:** KNN, KDE e mistura gaussiana incluem `feature_weighting`
  (`none` ou `coef`) e, com `coef`, `weighting_C` entre 0,01 e 10.

### Cobertura dos hiperparâmetros

Cada `build_<modelo>` expõe os hiperparâmetros da biblioteca que podem mudar a
AUC nestes dados, com o padrão da própria biblioteca (ou o valor já usado antes),
de modo que `run_all.py` reproduz exatamente as predições anteriores. Uma revisão
modelo a modelo acrescentou ao espaço de busca:

| Modelo | Acrescentado |
|---|---|
| Árvore de decisão | `splitter`, `max_leaf_nodes`, `min_impurity_decrease` |
| Random Forest, Extra Trees | `max_leaf_nodes`, `min_impurity_decrease`, `ccp_alpha` |
| Gradient Boosting | `loss` (inclui `exponential`, equivalente ao AdaBoost), `criterion`, `min_samples_split`, `min_impurity_decrease`, parada antecipada |
| Hist. Gradient Boosting | parada antecipada, `class_weight`, `interaction_cst` (`no_interactions` vira uma GAM) |
| XGBoost | `grow_policy` e `max_leaves`, `colsample_bylevel`/`bynode`, `max_delta_step`, `max_bin`, booster DART (`rate_drop`, `skip_drop`), `max_cat_to_onehot` (só com `native`) |
| LightGBM | DART (`drop_rate`, `skip_drop`), `extra_trees`, `path_smooth`, `max_bin`, `feature_fraction_bynode`, `class_weight`, suavização das nominais nativas (`cat_smooth`, `cat_l2`, `max_cat_threshold`, `min_data_per_group`) |
| CatBoost | `bootstrap_type` com `bagging_temperature`/`subsample`, `border_count`, `grow_policy` com `min_data_in_leaf`/`max_leaves`, `one_hot_max_size` (UF em one-hot ou CTR), `rsm`, `leaf_estimation_iterations`, `auto_class_weights` |
| TabICL | `softmax_temperature`, `average_logits`, `outlier_threshold` |
| SVM linear | penalidade e perda (`l2`/`l1`, `hinge`/`squared_hinge`) |
| MLP | `solver` (`adam`/`lbfgs`), `validation_fraction`, `n_iter_no_change` |
| EBM | `max_bins`, `max_interaction_bins`, `inner_bags`, `smoothing_rounds`, `min_samples_leaf`, `max_leaves`, `reg_lambda`, `greedy_ratio`, `early_stopping_rounds` |
| RuleFit-like | `include_linear` (termos lineares junto das regras), `l1_ratio` |
| Mistura gaussiana | `n_init` |
| Árvore e floresta com encolhimento | `shrinkage_scheme`; a floresta também `criterion`, `bootstrap`/`max_samples` |
| RealMLP | `add_front_scale` (do espaço de busca do artigo) |
| TabM | `arch_type` (TabM ou TabM-mini), `d_embedding` |
| BART | `num_gfr` e `num_burnin` (sem GFR, exige aquecimento do MCMC) |
| Escore de risco | `select_top_m`, `num_ray_search` |
| Regressão simbólica | `populations`, conjunto de operadores unários |
| Isolation Forest, SGD One-Class SVM | `calibration_C`; no SGD também `learning_rate`, `eta0`, `average` |

Ficaram de fora parâmetros sem efeito no resultado (memória, threads, tolerâncias
numéricas) e os que só mudam a escala das probabilidades sem mudar a ordem (como
`balance_probabilities` do TabPFN), que não alteram AUC nem o limiar escolhido.
O TabPFN mantém só os ajustes de inferência documentados (`n_estimators`,
temperatura e forma de combinar as visões).

`artifacts/tuning/best_params.json` guarda, por modelo, a melhor AUC, a AUC do
baseline, o ganho, os argumentos prontos para `build_<modelo>` (`params`) e os
parâmetros no formato do Optuna (`trial_params`, aceitos por
`--seed-trial-json`). `run_all.py` lê esse arquivo (`src/tuned_params.py`): cada
modelo usa `params` quando o ganho (o da reavaliação, se houver) passa de 0,001
de AUC, e os padrões do arquivo caso contrário, porque ganhos menores ficam
dentro do ruído entre configurações nos mesmos folds. A escolha de cada modelo
vai para `artifacts/params_used.json`; `--defaults` ignora os ajustes e
`--min-tuned-gain` muda o corte.

### Reavaliação dos melhores trials

Com diferenças de ~0,002 de AUC entre boas configurações, o melhor de centenas de
trials é em parte o que teve sorte nos folds do ajuste, e sua AUC é otimista.
`--recheck-top K` reavalia os K melhores trials de cada modelo (sem duplicatas)
em folds novos (`--recheck-seed`, padrão 7, com `--recheck-repeats`, padrão 3),
junto com a configuração atual nos mesmos folds, e escolhe o vencedor por essa
AUC. `best_params.json` passa a trazer `selected_by: "recheck"`, o vencedor em
`params` e o detalhe em `recheck` (AUC reavaliada, baseline, ganho e todos os
candidatos). As AUCs reavaliadas ficam em cache no estudo; um novo ajuste
reescreve a entrada com `selected_by: "tuning"`, e a reavaliação deve ser refeita.

```bash
uv run python scripts/tune.py --hours 8 --repeats 2       # ajuste
uv run python scripts/tune.py --n-trials 0 --recheck-top 10  # só reavaliação
```

Num teste curto, o vencedor do ajuste do LightGBM (0,7337) caiu para 0,7319 em
folds novos, e outro trial passou à frente: exatamente o efeito que a
reavaliação corrige.

### Ajuste com dois objetivos (AUC e LR−)

No ranking, a AUC é agrupada em faixas de 0,010 a partir da maior, e o desempate
é a LR−. Dentro de um modelo o ajuste move a AUC em ~0,002, então trocar um pouco
de AUC por uma LR− melhor pode valer a pena. A LR− depende dos ~20 pacientes de
menor risco do fold e é ruidosa demais para guiar o Optuna; o segundo objetivo é
a AUC parcial do fundo do ranking, `roc_auc_score(1 - y, -p, max_fpr=0.02)`
(`src/lr_tuning.py`): invertidos rótulo e escore, o eixo x é a fração de óbitos
abaixo do limiar e o y, a especificidade, e a LR− de cada limiar é x / y.

`scripts/tune_lr.py` roda um estudo multiobjetivo por modelo, separado dos de AUC
(sufixo `" (auc+fundo)"`, sem poda, que o Optuna não oferece nesse caso) e grava a
fronteira de Pareto em `artifacts/tuning/pareto_<modelo>.json`. Não altera
`best_params.json`: a escolha entre os candidatos é feita no ensaio de LR−.

```bash
uv run python scripts/tune_lr.py --names lightgbm --hours 6
uv run python scripts/tune_lr.py --names catboost --hours 6
```

No ensaio, a fronteira do LightGBM (4.296 trials) não superou o LightGBM de
`best_params.json` em LR−: o fundo com `max_fpr=0.02` cobre as ~355 linhas OOF de
menor risco (72 óbitos), mas o limiar de ~8 "cura" só usa as ~32 primeiras.

#### Objetivo `lr`: o ensaio como objetivo

Com `--objective lr`, cada trial gera o OOF de cada repetição (padrão 5 × 4) e
roda nele o ensaio de LR− (200 divisões fixas por repetição; limiar fixo-k no
restante, LR− em 1.605 linhas). O valor do trial é P(LR− = 0) − P(LR− infinita).
A AUC entra como restrição do TPE: no máximo `--auc-margin` (0,003) abaixo da AUC
do modelo de `best_params.json` nos mesmos folds, avaliado no início do estudo
como referência.

As ~32 linhas do fundo são quase os mesmos pacientes em todas as repetições e
semente de folds, então reavaliar em folds novos não detecta um ajuste a esses
pacientes. `--holdout` (0,25) deixa essa fração das linhas fora do objetivo: o
limiar é escolhido nas demais e a LR− nelas é só relatada no fim (uma medida por
repetição, ruidosa, mas independente). Estudo `" (lr-direto)"`; os 10 melhores
trials viáveis vão para `artifacts/tuning/lr_direto_<modelo>.json` e entram no
ensaio com `--lr-direto`.

```bash
uv run python scripts/tune_lr.py --objective lr --names lightgbm --hours 6
uv run python scripts/rehearse_lr.py --models lightgbm tabpfn_finetuned --lr-direto lightgbm --cura 6 8 --no-exact
```

**Resultado: o ajuste direto da LR− se ajusta ao ruído.** Com ~6 "cura", após
~3 horas (LightGBM: 251 trials, 178 acima do piso de AUC; TabPFN ajustado: 30), o
melhor LightGBM chegou a 89% de LR− = 0 no objetivo, contra 67% da referência,
perdendo só 0,0007 de AUC. No holdout, porém, a pontuação no objetivo não previu
nada (correlação de postos com a LR− do holdout de −0,11 no LightGBM e 0,01 no
TabPFN ajustado):

| LightGBM (trials viáveis) | Objetivo | Holdout: P(LR− = 0) | Holdout: LR− média |
|---|---|---|---|
| Referência (`best_params.json`) | 0,656 | 0,75 | 0,027 |
| Quartil superior no objetivo | 0,803 | 0,36 | 0,081 |
| Quartil inferior no objetivo | 0,570 | 0,45 | 0,095 |

O TPE aprende as ~25 linhas de menor risco da parte usada no objetivo, e isso não
se transfere a pacientes novos. Os estudos foram interrompidos e os parâmetros de
`best_params.json` mantidos. O ensaio com `--lr-direto` não serve para julgar
esses trials, porque mede a LR− em todas as linhas, inclusive nas que os
escolheram.

### Ensaio de LR−

`scripts/rehearse_lr.py` compara candidatos (parâmetros de `best_params.json`,
padrões, trials da fronteira de Pareto até `--pareto-window` de AUC abaixo do
melhor e blends por média de logits) e regras de limiar sob o mesmo ensaio. Cada
candidato gera OOF em folds não usados no ajuste (5 × 3, semente 7, em cache em
`artifacts/rehearsal/oof/`). Para cada repetição, 200 divisões estratificadas
escolhem o limiar em 4.727 linhas e medem LR− e F1 nas outras 1.605, o tamanho
do teste. Regras: `regra` (a do projeto), `fixo-k` (limiar que deixa ~k "cura"
esperados no teste) e `exato-k` (exatamente os k menores do teste; usa as
probabilidades do teste, não os rótulos, e só vale se a organização confirmar que
é permitido). A tabela traz LR− mediana e média, frações de LR− = 0 e infinita,
"cura" mediano, F1 e a fração de ensaios em que cada combinação venceu as demais;
vai para `artifacts/rehearsal/lr_rehearsal.csv`.

```bash
uv run python scripts/rehearse_lr.py --models lightgbm catboost xgboost tabpfn_finetuned --blend catboost,xgboost,tabpfn_finetuned --pareto lightgbm catboost
```

## Análise de erros e limites do modelo

Análises exploratórias para entender onde os modelos erram e se ainda há sinal a
extrair. Nenhuma delas alimenta o treinamento ou a submissão.

### Onde o LightGBM erra (OOF)

Comparando grupos das probabilidades OOF do LightGBM:

- **Óbitos perdidos** (óbitos entre os 20% de menor risco) são jovens (idade
  média de 21 anos) e sem comorbidades;
- **Falsos alarmes** (sobreviventes entre os 20% de maior risco) são idosos
  (idade média de 81 anos) e com comorbidades.

A idade domina o ranking: dentro de cada faixa etária a AUC cai para 0,58–0,64.
Os 26 atributos dizem pouco além de "quem é idoso e doente".

### Descrição dos erros com o SINAN (apenas leitura)

Segundo resposta da organização por e-mail, é permitido consultar os microdados
públicos do SINAN (dengue, 2023–2025) para entender os dados, desde que nada seja
copiado nem entregue ao modelo. Cada linha de **treino** foi ligada ao registro do
SINAN cujas 26 colunas e desfecho coincidem com um único registro: 3.695 das
6.332 linhas (58%). Nenhuma linha de teste foi usada, e nenhum dado, agregado ou
atributo derivado do SINAN entra no treinamento ou na submissão.

- Quase todos os pacientes ligados têm classificação final **dengue grave**
  (100% dos óbitos e dos falsos alarmes, 91% dos sobreviventes bem
  classificados).
- Os óbitos perdidos tinham sinais de **choque** com frequência muito maior que
  os sobreviventes corretamente classificados: pulso fraco 43% contra 7%,
  extremidades frias 61% contra 16%, hipotensão 45% contra 12%.
- Os óbitos perdidos morreram mais rápido: mediana de 6 dias dos sintomas ao
  óbito, contra 9 nos óbitos detectados.
- Entre os 40 pacientes ligados de menor risco (a zona dos "cura"), 4 morreram.

**O choque é previsível pelas 26 colunas?** Não. LightGBM com validação cruzada
de 5 folds nos 3.695 pacientes ligados (choque = pulso fraco, extremidades frias,
hipotensão ou enchimento capilar lento; 60% deles):

| Tarefa | AUC |
|---|---|
| Choque a partir das 26 colunas | 0,571 (0,613 abaixo de 40 anos) |
| Óbito a partir das 26 colunas | 0,767 |
| Óbito se o choque fosse conhecido | 0,853 |

O subconjunto ligado é enviesado (72% de óbitos), por isso as AUCs só se
comparam entre si. O óbito foi de 88% com choque e 49% sem. Conhecer o choque
somaria ~0,09 de AUC, mas a informação não está nas colunas do teste, e um
modelo de choque treinado nas mesmas colunas não acrescenta nada que o modelo de
óbito já não extraia. Os erros restantes vêm de informação ausente, não de falta
de ajuste.

### Modelos de linguagem sobre o paciente em texto

Cada linha foi convertida em um texto em inglês (idade, sexo, raça, UF, sintomas
presentes e ausentes, comorbidades), usando apenas os nomes das variáveis do
formulário de dengue. Divisão estratificada 80/20 (semente 2026):

| Modelo | Uso | AUC |
|---|---|---|
| Kev-4B (Qwen3.5, cabeça de ponteiro) | zero-shot, todas as linhas | 0,7155 |
| MedGemma 1.5 4B | zero-shot, P(Yes)/(Yes+No) | 0,6823 |
| Kev-0.8B | ajuste fino (LoRA) | aprendeu quase só a idade |
| Kev-4B | ajuste fino (LoRA), 20% de teste | 0,7069 |
| LightGBM | mesmos 20% de teste | 0,7266 |

Combinar o escore do LLM com o LightGBM (média ou como atributo) ganhou ~0,001,
dentro do ruído. Os LLMs não foram adotados.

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

O projeto requer Python 3.11 ou superior e as bibliotecas definidas em
`config/requirements.txt`: NumPy, pandas, scikit-learn, joblib, Matplotlib,
CatBoost, XGBoost, LightGBM, InterpretML Core (EBM), TabICL, TabPFN, PyTorch,
pytabkit (RealMLP e TabM), imodels (FIGS e encolhimento hierárquico), stochtree
(BART), fasterrisk (escore de risco) e PySR (regressão simbólica). Com pip,
instale o `fasterrisk` com `--no-deps`. `pyproject.toml` lista as mesmas bibliotecas
mais o Optuna, com o PyTorch vindo do índice CUDA 13.2, e `uv.lock` trava as
versões.

Na primeira execução de TabICL e TabPFN, os pacotes obtêm automaticamente os
checkpoints pré-treinados. Assim, o comando único precisa de acesso à internet enquanto esses
arquivos ainda não estiverem em cache; as execuções posteriores reutilizam o cache.

```bash
uv sync
uv run python scripts/run_all.py
```

Sem uv:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r config/requirements.txt
python -m pip install --no-deps fasterrisk
python scripts/run_all.py
```

Para repetir exatamente a comparação, mantenha o mesmo arquivo de treinamento,
o número de folds e a semente `2026`. Pode-se usar `--seed` e `--folds` para
experimentos, mas esses parâmetros devem ser registrados ao comparar resultados.
