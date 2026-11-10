# Slides draft: ERAMIA-RS 2026 winner's presentation

**Version: `--cura 6`** (exactly the 6 lowest-risk test patients are called "cura"). The fixed-threshold version is [slides_draft_0168.md](slides_draft_0168.md).

9 slides. Each slide lists its title, the text on it and the visual. Slide text is in Portuguese. `[colchetes]` are filled in after the official scores come out.

Nothing in this deck mentions the data's original source, record linkage, years or external records. Variables keep their competition names (`comorbidade5`, `dadoclin3`, …).

---

## 1. Capa

**Sobretítulo:** ERAMIA-RS 2026 · Code Challenge
**Título:** Predição de óbitos em pacientes hospitalizados
**Equipe:** Augusto Mattei Grohmann · Bruno Samuel Ardenghi Gonçalves · Leonardo Rocha dos Santos

Visual: dark background, no image.

## 2. A regra

**Título:** Como o ranking é decidido

Visual: a horizontal AUC axis (0,72–0,76) with team dots. A shaded band covers the 0,010 below the leader, with the dots inside it in blue and those outside in grey.

Two columns below:

| | Probabilidades | Limiar |
|---|---|---|
| Decide | AUC | LR− e F1 |
| Meta | Ordenar bem todos os pacientes | Chamar de "cura" só quem quase certamente sobrevive |
| Extremos | — | LR− = 0 se nenhum "cura" morreu; LR− = ∞ se ninguém é "cura" |

Closing line: Com erro padrão de ±0,012 na AUC do teste, a disputa se decide em poucos pacientes entre 1.605.

## 3. Dados e busca

**Título:** Modelos testados

Stat row at the top:
- **6.332** pacientes no treino (1.605 no teste)
- **0,718** de AUC usando só `sociodemografico3`

Visual below: a dot strip chart with one row per family and one dot per model, on an AUC axis from 0,715 to 0,740, with the 0,73–0,74 strip shaded. The models are 36 from our comparison (`artifacts/metrics.csv`, 5-fold CV) plus two from Bruno's runs (†, 5 × 5 CV):

| Família | Modelos (AUC) |
|---|---|
| Gradient boosting | XGBoost 0,737 · LightGBM 0,737 · CatBoost 0,737 · HistGradientBoosting 0,736 · Gradient Boosting do scikit-learn 0,735 |
| Fundação tabular | TabPFN com ajuste fino 0,737 · TabFM 0,737† · TabPFN 0,736 · TabICL 0,736 |
| Florestas | Extra Trees 0,736 · Random Forest 0,735 · Random Forest com encolhimento hierárquico 0,735 |
| Ensembles | AutoGluon 0,736† · Stacking 0,735 |
| Aditivos e regras | EBM 0,734 · BART 0,733 · RuleFit 0,730 · FIGS 0,726 · Escore de pontos inteiros 0,724 |
| Lineares | Regressão logística 0,733 · SVM linear 0,733 · Logística com intercepto aleatório 0,733 · Elastic net 0,733 |
| Redes neurais | TabM 0,734 · RealMLP 0,730 · MLP 0,728 |
| Generativos | QDA 0,733 · LDA 0,732 · KDE 0,729 · AODE 0,728 · Naive Bayes de Bernoulli 0,720 · Mistura gaussiana 0,720 |
| Vizinhança e kernel | KNN 0,731 · SVM RBF 0,729 |
| Outros | SVM de uma classe 0,730 · Regressão simbólica 0,719 · Árvore de decisão 0,718 · Árvore com encolhimento hierárquico 0,718 |

Legenda: As variáveis têm um teto, e todas as famílias chegam nele. Fora do eixo: Isolation Forest (0,561) e classificador constante (0,500).

## 4. O modelo final

**Título:** Modelo final

Diagram: 26 colunas originais → [LightGBM × 5 sementes] + [XGBoost × 5 sementes] → média das probabilidades → P(óbito)

| | LightGBM | XGBoost |
|---|---|---|
| Árvores | 1.167, com 9 folhas | 366, profundidade 6 |
| Destaque | Penalidade L2 forte, `sociodemografico4` e `sociodemografico5` como categóricas | Um terço das colunas por árvore |

Rodapé: Roda em CPU de notebook em ~6 s. Sem GPU, sem chave de licença, sem downloads.

## 5. Validação

**Título:** Validação

- Validação cruzada estratificada 5 × 5, com as mesmas partições para todos os modelos
- Hiperparâmetros ajustados em outras partições; 0,738 com ajuste totalmente aninhado
- Também testamos outras formas de ajuste (otimizar direto a LR−, ajustar o ensemble em conjunto), e todas pioraram fora da amostra
- Adicionar CatBoost, TabPFN, EBM ou regressão logística mudou a AUC em 0,001 ou menos
- Probabilidades calibradas: inclinação 1,08 e intercepto −0,02 (ideal: 1 e 0)

## 6. O limiar

**Título:** Escolha do limiar

Visual: a mirrored histogram of out-of-fold predicted risk, with survivors above the axis (blue), deaths below (orange) and a dashed line at the cut that leaves 6 of every 1.605 patients below it (about 0,4%).

Side column, from 200 complete refits with 1.605 held-out patients:
- **LR− = 0** em 75,5%
- **LR− infinita** em 0%
- O número 6 foi escolhido só com os dados de treino

## 7. Contra rivais simulados

**Título:** Limiar contra rivais simulados

Text above the chart: Simulamos 72 equipes rivais com os nossos próprios modelos: 6 modelos, cada um com 12 limiares (agressivos, moderados ou convencionais), todas na mesma faixa de AUC.

Visual: a line chart over the exact number of patients called "cura" (x: 1, 2, 3, 4, 5, 6, 8, 10), with two lines labelled at their ends, not in a legend. The point at 6 is highlighted and labelled "nossa escolha". The data is from `results/exact_k_holdouts.csv` (200 complete refits):

| "Cura" | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| Chance de LR− = 0 | 99,5% | 98% | 93,5% | 90% | 84,5% | 75,5% | 61,5% | 47,5% |
| Vitória contra rivais agressivos | 56% | 66% | 73% | 80% | 77% | 78% | 73% | 70% |

Line below the chart: Menos "cura": LR− = 0 mais vezes. Mais "cura": F1 maior.

Side text:
- Contra rivais moderados e convencionais, vencemos mais de 93% das vezes em qualquer contagem, por isso o gráfico mostra só os agressivos
- Por que 6 e não 4: o 4 vence mais nos reajustes (80%), mas cai para 71% nas predições out-of-fold. O 6 fica entre 75% e 78% nos dois testes.

Sources: `results/exact_k_holdouts.csv` (moderate and conventional win rates 93,3–99,5% for every count; k = 4: 79,8%; k = 6: 78,4%) and `results/exact_k_oof.csv` (k = 4: 71,3%; k = 6: 75,3%), training data only.

## 8. O que o modelo aprendeu

**Título:** O que o modelo aprendeu

Left, bars of mean SHAP importance (log-odds, LightGBM):
- `sociodemografico3`: 0,57
- `comorbidade5`: 0,15
- `sociodemografico4`: 0,13
- `dadoclin3`, `dadoclin1`, `dadoclin7`: 0,06–0,09

Right, two short panels:
- **Um padrão surpreendente:** quase todos os dados clínicos reduzem o risco quando valem 1. A mortalidade é de 72% sem nenhum marcado e de 37% com 10 ou mais. A relação vale dentro de cada faixa de `sociodemografico3`.
- **Onde o modelo erra:** os óbitos perdidos têm `sociodemografico3` baixo (média de 20) e quase nunca comorbidades. Dentro de faixas de `sociodemografico3`, a AUC cai para 0,59–0,64.

Sources: sign counts from `data/final_treino_val.csv` (0 marked: 107 of 149 died; 10 or more: 53 of 145). Missed deaths are deaths among the lowest 20% of the final blend's out-of-fold predictions (`final_s5.npy`, 5 repeats: mean 20,1–20,7, 6–7% with any comorbidity). Within-band AUC from Bruno's journal, entry 19.

## 9. Encerramento

**Título:** Conclusões

No teste: **AUC [x,xxx] · [n] "cura" · LR− [valor]**

- As 26 variáveis têm um teto: dezenas de modelos chegaram a 0,73–0,74 de AUC
- Com AUCs empatadas, o limiar decide: chamamos de "cura" só os 6 pacientes de menor risco
- Um modelo simples bastou: dois modelos de árvores

Obrigado · código e registro completo dos experimentos na nossa submissão
