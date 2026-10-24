# Fonte provável dos dados e significado das variáveis

O regulamento anonimiza os atributos "para dificultar a identificação de sua
fonte original" e promete revelar a fonte no dia do evento. Este documento
registra o que foi inferido antes disso, com o grau de confiança de cada
conclusão. **Nada aqui é confirmado pela organização**; são hipóteses apoiadas
pelos dados.

## Resumo

| Item | Conclusão | Confiança |
|---|---|---|
| Fonte | SIVEP-Gripe (SRAG), Ministério da Saúde | Alta |
| Recorte | Pacientes com COVID-19 confirmada internados em UTI | Média-alta |
| `sociodemografico1` | Sexo (1 = masculino) | Alta |
| `sociodemografico2` | Gestante (só mulheres) | Alta |
| `sociodemografico3` | Idade em anos | Alta |
| `sociodemografico4` | UF, códigos em ordem alfabética das siglas (1 AC … 27 TO) | Alta nas UFs grandes; baixa nas pequenas |
| `sociodemografico5` | Raça/cor IBGE (1 branca, 2 preta, 3 amarela, 4 parda, 5 indígena) | Alta |
| `comorbidade5` | Cardiopatia (inclui hipertensão) | Alta |
| `comorbidade6` | Diabetes | Alta |
| `comorbidade7` | Doença renal crônica (2ª opção: pneumopatia) | Média |
| `comorbidade2` | Obesidade | Baixa-média |
| `comorbidade1` | Imunodepressão ou doença neurológica | Baixa |
| `comorbidade3`, `comorbidade4` | Sem correspondência clara | — |
| `dadoclin*` | Sintomas da ficha do SIVEP (13) mais um campo extra | Média para o conjunto; baixa para cada um |

## Recorte: COVID-19 em UTI

Comparação com os microdados do SIVEP-Gripe de 2021 (1.731.290 registros),
mantendo só evolução conhecida (1 = cura, 2 = óbito por SRAG):

| Subconjunto do SIVEP 2021 | n | Óbito | Idade mediana | Homens |
|---|---|---|---|---|
| Todos com desfecho | 1.510.295 | 29,1% | 56 | 54,6% |
| COVID-19 confirmada | 1.128.780 | 33,6% | 57 | 55,7% |
| **COVID-19 confirmada + UTI** | 378.511 | **57,7%** | **59** | 56,9% |
| **`final_treino_val.csv`** | 6.332 | **57,2%** | **58** | **49,2%** |

Óbito e idade coincidem com COVID-19 em UTI. A proporção de homens não: a
amostra parece ter sido selecionada de forma a equilibrar os sexos, ou vem de
outro ano (só 2021 foi comparado). A amostra também não é proporcional às UFs
(SP tem 2.122 dos 6.332 registros).

## Variáveis sociodemográficas

- **Sexo e gestação:** `sociodemografico2 = 1` só ocorre com
  `sociodemografico1 = 0` (80 mulheres, nenhum homem). É a única coluna restrita
  a um sexo. Das 80, 76 têm de 15 a 45 anos (pico entre 20 e 25), e o marcador
  cobre 7,2% das mulheres de 15 a 45 anos. O óbito é menor (33,8% contra 39,9%
  nas demais mulheres de 15 a 45 anos), coerente com a internação mais precoce
  de gestantes. No SIVEP, gestação (`CS_GESTANT`) fica no bloco do paciente,
  como aqui; puerpério fica entre os fatores de risco. Não é possível separar
  gestação de puerpério pelos dados.
- **Erros prováveis:** 4 gestantes com 59, 68, 71 e 80 anos.
- **UF:** a ordem alfabética das siglas foi inferida na EDA pela composição
  racial (RS, SC, PR e SP são os quatro códigos mais brancos; ver
  `eda/final-treino-val/.../report.md`). Comparando a composição racial de cada
  código com a de cada UF no SIVEP, a hipótese é confirmada para as 9 UFs grandes
  ou distintas (SP, PR, SC, RS, RJ, MG, MS, ES, CE). As UFs pequenas e as do
  Norte/Nordeste, majoritariamente pardas, não se distinguem por esse critério;
  nada contradiz a hipótese entre as UFs com amostra grande.

## Comorbidades

Cada coluna foi comparada aos fatores de risco do SIVEP pela prevalência por
faixa etária × sexo × desfecho, pela proporção de homens e pela razão de chances
de óbito ajustada por idade e sexo (OR). Referência: COVID-19 + UTI.

| Coluna | Prev. | Idade med. | Homens | OR | Melhor par no SIVEP | Prev. | Idade med. | Homens | OR |
|---|---|---|---|---|---|---|---|---|---|
| `comorbidade5` | 39,4% | 72 | 49% | 1,50 | Cardiopatia | 35,6% | 66 | 54% | 1,24 |
| `comorbidade6` | 20,7% | 71 | 48% | 1,35 | Diabetes | 24,9% | 65 | 52% | 1,29 |
| `comorbidade7` | 6,3% | 72 | 63% | 1,82 | Doença renal | 3,9% | 66 | 61% | 1,77 |
| `comorbidade2` | 3,2% | 56 | 39% | 1,47 | Obesidade | 14,1% | 53 | 49% | 1,46 |
| `comorbidade1` | 3,3% | 39 | 52% | 2,39 | Imunodepressão | 2,1% | 61 | 52% | 1,81 |
| `comorbidade3` | 1,0% | 58 | 59% | 0,89 | (hematológica, ajuste ruim) | 0,6% | 63 | 51% | 1,55 |
| `comorbidade4` | 2,5% | 60 | 67% | 0,97 | (asma, ajuste ruim) | 2,4% | 55 | 41% | 0,99 |

- **Cardiopatia e diabetes:** melhor par em todas as comparações (todos os
  registros e COVID-19 + UTI). Aparecem juntas duas vezes mais que o acaso, e
  são cerca de 1,7 e 2,4 vezes mais frequentes entre gestantes que nas demais
  mulheres de 15 a 45 anos (hipertensão e diabetes gestacionais).
- **`comorbidade7`:** doença renal nas duas referências (OR e proporção de
  homens quase iguais); pneumopatia é a segunda opção.
- **`comorbidade1`:** é a de maior OR e a mais frequente em crianças (6,5% de 5 a
  17 anos), caindo com a idade. Imunodepressão é o melhor par pelo OR; doença
  neurológica também é comum em crianças no SIVEP, mas volta a subir após os 80,
  o que não ocorre aqui.
- **`comorbidade3` e `comorbidade4`:** nenhum fator de risco se ajusta bem.

## Dados clínicos

Os 14 `dadoclin` seguem a estrutura dos 13 sintomas da ficha (febre, tosse, dor
de garganta, dispneia, desconforto respiratório, saturação baixa, diarreia,
vômito, dor abdominal, fadiga, perda de olfato, perda de paladar, outros), mais
um campo:

- **Prevalências:** cinco itens muito comuns (46% a 80%), como dispneia,
  saturação baixa, tosse, desconforto respiratório e febre no SIVEP (53% a 78%),
  um grupo intermediário e um grupo raro.
- **Pares:** `dadoclin2` + `dadoclin5` é o par mais associado (5 vezes o acaso),
  como perda de olfato + paladar no SIVEP (9 vezes); `dadoclin4`, `dadoclin9` e
  `dadoclin14` formam o grupo gastrointestinal (dor abdominal, vômito, diarreia),
  com `dadoclin4` provavelmente dor abdominal (4,6% contra 5,1%). `dadoclin12`
  corresponde a fadiga nas duas referências.
- **Diferença importante:** aqui quase todos os sintomas têm OR de óbito abaixo
  de 1, e quanto mais sintomas marcados, menor o óbito. No SIVEP, dispneia,
  desconforto respiratório e saturação baixa têm OR acima de 1. Os sinais
  respiratórios não se separam individualmente; é provável que a codificação
  ("não" e "ignorado" juntos como 0) ou o preenchimento difiram.

## Uso permitido deste conhecimento

O regulamento exige que as decisões sejam tomadas "sem acesso aos rótulos
verdadeiros do conjunto de teste final". O conjunto de teste (1.605 casos)
provavelmente vem da mesma base pública, então:

- **Não usar** os microdados do SIVEP para treinar, aumentar os dados,
  calibrar ou cruzar registros: isso pode expor rótulos de pacientes do teste.
- **Usar com segurança:** conhecimento agregado e de domínio (por exemplo, que
  cardiopatia, diabetes e doença renal aumentam o risco), interpretação das
  variáveis no relatório e checagens de plausibilidade do modelo.
- Em caso de dúvida, consultar a organização (codechallenge.eramia26@gmail.com).

## Reprodução

`eda/sivep/sivep_match.py` refaz todas as comparações. Os microdados do SIVEP
(`INFLUD21-01-05-2023.csv`, cerca de 1 GB, OpenDataSUS) foram usados apenas nesta
análise descritiva, nunca no treinamento, e ficam fora do projeto:

```bash
curl -o /caminho/fora/do/projeto/INFLUD21.csv https://d26692udehoye.cloudfront.net/SRAG/2021/INFLUD21-01-05-2023.csv
uv run python -I eda/sivep/sivep_match.py /caminho/fora/do/projeto/INFLUD21.csv data/final_treino_val.csv
```
