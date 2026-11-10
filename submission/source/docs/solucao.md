# Descrição da solução: ERAMIA-RS 2026, Code Challenge

## Linguagem e ferramentas

- **Linguagem:** Python 3.14.
- **Ambiente:** uv 0.11 (Python e dependências; versões exatas em `uv.lock`), git,
  Linux.
- **Hardware:** notebook com CPU de 12 threads; GPUs só nas comparações.

## Bibliotecas

| Biblioteca | Versão | Uso |
|---|---|---|
| LightGBM, XGBoost | 4.7.0, 3.4.1 | Modelo final; SHAP (TreeSHAP) |
| scikit-learn | 1.9.1 | Validação cruzada, AUC, regressão logística, random forest |
| pandas / NumPy | 3.1.0 / 2.5.4 | Leitura e manipulação dos dados |
| joblib | 1.6.0 | Paralelização da validação cruzada |
| Optuna | 5.0.0 | Busca de hiperparâmetros |
| CatBoost, interpret (EBM), TabPFN / PyTorch, TabICL, TabFM, pytabkit (RealMLP, TabM) | 1.2.10, 0.7.8, 9.2.0 / 2.14.1, 2.2.0, 1.0.1, 1.7.3 | Modelos comparados e descartados |
| AutoGluon Tabular | 1.6.3 | Ensemble descartado (`extreme`, GPU) |

## Método

1. **Validação:** 5-fold estratificado repetido 5 vezes (semente 2026), com as mesmas
   partições para todos os modelos. A busca de hiperparâmetros usou outras partições
   (3 × 5-fold, semente 7), para que a AUC reportada não seja o máximo da busca.
2. **Atributos:** as 26 variáveis originais, sem transformação; `sociodemografico4`
   entra como categórica no LightGBM. Atributos derivados e a remoção de
   variáveis fracas não melhoraram a AUC.
3. **Modelo:** média das probabilidades de um LightGBM e um XGBoost ajustados, cada um
   com 5 sementes, treinados nos 6.332 registros. AUC-ROC na validação cruzada: 0,740
   (0,738 refazendo a busca de hiperparâmetros dentro de cada partição). Regressão
   logística, random forest, extra trees, CatBoost, EBM, RealMLP, TabM e modelos de
   fundação tabulares (TabPFN v2 e v3.5, TabICLv2, TabFM) ficaram entre 0,728 e 0,737;
   nem eles nem o stacking de todos melhoraram o ensemble.
4. **Limiar:** só os 6 registros de menor probabilidade do teste são classificados como
   cura (0). O número 6 foi escolhido só com o treino e validação: predições out-of-fold e
   200 partições de teste simuladas de 1.605 casos, cada uma com o modelo retreinado. O
   limiar é um único valor, entre a 6ª e a 7ª menor probabilidade, aplicado a todos os
   registros. Nas partições simuladas, a LR− foi 0 em 76% e nunca infinita.

## Interpretação do modelo

SHAP (LightGBM e XGBoost) e EBM (AUC 0,735) apontam as mesmas variáveis, na mesma ordem:

| Variável | Importância média (log-odds, SHAP do LightGBM) | Efeito |
|---|---|---|
| sociodemografico3 (idade) | 0,57 | Baixo dos 5 aos 25 anos, um pouco maior em bebês, crescente depois |
| comorbidade5 | 0,15 | Aumenta o risco (mortalidade 73% com, 47% sem) |
| sociodemografico4 | 0,13 | Acompanha a mortalidade bruta de cada categoria (r = 0,82) |
| dadoclin3, dadoclin1, dadoclin7 | 0,06–0,09 | Diminuem o risco quando presentes |

- Quase todas as variáveis clínicas diminuem o risco quando valem 1: a mortalidade cai de
  72% (nenhuma marcada) para 0 de 11 (13 marcadas), o que sugere que 1 indica
  "informado" mais do que "sintoma presente". As comorbidades aumentam o risco.
- Interações respondem por cerca de 40% das atribuições do XGBoost e 30% da importância
  do EBM, principalmente idade × sociodemografico4.

## Calibração e subgrupos

As probabilidades estão calibradas: inclinação 1,08 e intercepto −0,02 (ideal 1 e 0),
Brier 0,2025 (0,2448 prevendo a taxa base). A AUC é parecida entre os grupos de
sociodemografico1 (0,730 e 0,749) e sociodemografico5 (0,728 a 0,751) e nas seis maiores
categorias de sociodemografico4 (0,670 a 0,794). Dentro de uma faixa etária cai para 0,59
a 0,64.

## Como reproduzir

`README.md` traz os passos com pip (Python 3.12 ou mais novo, versões de
`requirements.txt`) ou com uv:

```bash
uv sync
uv run python predict.py teste.csv submissao.csv   # gera id,prob,desfecho
```

`predict.py` treina o modelo com `data/final_treino_val.csv` e aplica um único limiar, entre a 6ª e a
7ª menor probabilidade do teste (desfecho = 1 quando prob ≥ limiar).
