# Fonte dos dados e significado das variáveis

O regulamento anonimiza os atributos "para dificultar a identificação de sua
fonte original" e promete revelar a fonte no dia do evento. Este documento
registra o que foi inferido antes disso. **Nada aqui é confirmado pela
organização**, mas a evidência é forte: as linhas de treino coincidem, coluna a
coluna, com registros dos microdados públicos.

## Resumo

| Item | Conclusão | Confiança |
|---|---|---|
| Fonte | SINAN, notificações de dengue (Ministério da Saúde, OpenDataSUS) | Alta |
| Recorte | Casos internados, quase todos dengue grave confirmada em laboratório | Alta |
| `DESFECHO` | 1 = óbito pelo agravo (`EVOLUCAO` = 2), 0 = cura (`EVOLUCAO` = 1) | Alta |
| `sociodemografico1` | Sexo (1 = masculino) | Alta |
| `sociodemografico2` | Gestante (`CS_GESTANT` 1 a 4) | Alta |
| `sociodemografico3` | Idade em anos | Alta |
| `sociodemografico4` | UF de residência, códigos em ordem alfabética das siglas (1 AC … 27 TO) | Alta |
| `sociodemografico5` | Raça/cor IBGE (1 branca, 2 preta, 3 amarela, 4 parda, 5 indígena) | Alta |
| `dadoclin1` a `dadoclin14` | Sinais e sintomas da ficha de dengue (tabela abaixo) | Alta |
| `comorbidade1` a `comorbidade7` | Doenças preexistentes da ficha de dengue (tabela abaixo) | Alta |

## Como foi identificado

**Hipótese anterior, descartada.** A primeira hipótese foi o SIVEP-Gripe
(COVID-19 em UTI), porque óbito (57%) e idade mediana (58) coincidem com esse
recorte. Comparações por prevalência não confirmaram os sintomas: no SIVEP,
dispneia e saturação baixa aumentam o risco, mas aqui quase todos os sintomas o
reduzem. O script dessa comparação continua em `eda/sivep/sivep_match.py`.

**SINAN dengue.** Os microdados de dengue de 2023 a 2025 (`DENGBR23` a
`DENGBR25`) têm 8.048.747 notificações com evolução conhecida, das quais 9.385
óbitos pelo agravo. Cada linha de **treino** foi procurada entre elas pelas 26
colunas mais o desfecho:

- **3.695 das 6.332 linhas (58%)** coincidem com exatamente um registro. As demais
  coincidem com vários registros (perfis comuns) ou vêm de anos não consultados.
- Ano das linhas ligadas: 719 de 2023, 2.956 de 2024 e 20 de 2025.
- Nos grupos de pacientes ligados, 92% a 100% foram internados, 91% a 100% têm
  classificação final de dengue grave e 95% a 100% foram confirmados em
  laboratório.

A amostra não é proporcional à base: tem 57% de óbitos, e nos microdados os
óbitos são uma fração mínima mesmo entre os internados.

**Cada coluna, uma a uma.** Para cada coluna, a ligação foi refeita sem ela, e o
valor da coluna foi comparado aos campos candidatos do registro encontrado
(`eda/sinan/sinan_columns.py`):

| Coluna | Campo do SINAN | Concordância | 2º melhor campo |
|---|---|---|---|
| `dadoclin1` | Cefaleia (`CEFALEIA`) | 99,2% | 68,4% |
| `dadoclin2` | Artrite (`ARTRITE`) | 99,6% | 92,4% |
| `dadoclin3` | Leucopenia (`LEUCOPENIA`) | 99,4% | 77,7% |
| `dadoclin4` | Prova do laço positiva (`LACO`) | 99,7% | 93,2% |
| `dadoclin5` | Conjuntivite (`CONJUNTVIT`) | 99,8% | 93,4% |
| `dadoclin6` | Mialgia (`MIALGIA`) | 98,9% | 69,8% |
| `dadoclin7` | Dor retro-orbital (`DOR_RETRO`) | 99,4% | 80,7% |
| `dadoclin8` | Náusea (`NAUSEA`) | 99,1% | 73,8% |
| `dadoclin9` | Petéquias (`PETEQUIA_N`) | 99,4% | 88,1% |
| `dadoclin10` | Artralgia (`ARTRALGIA`) | 99,2% | 81,4% |
| `dadoclin11` | Vômito (`VOMITO`) | 99,0% | 73,9% |
| `dadoclin12` | Dor nas costas (`DOR_COSTAS`) | 99,5% | 78,8% |
| `dadoclin13` | Febre (`FEBRE`) | 99,3% | 69,5% |
| `dadoclin14` | Exantema (`EXANTEMA`) | 99,6% | 88,8% |
| `comorbidade1` | Doença hematológica (`HEMATOLOG`) | 100,0% | 95,7% |
| `comorbidade2` | Doença autoimune (`AUTO_IMUNE`) | 99,9% | 95,9% |
| `comorbidade3` | Doença ácido-péptica (`ACIDO_PEPT`) | 100,0% | 96,6% |
| `comorbidade4` | Hepatopatia (`HEPATOPAT`) | 99,9% | 96,8% |
| `comorbidade5` | Hipertensão (`HIPERTENSA`) | 99,2% | 69,8% |
| `comorbidade6` | Diabetes (`DIABETES`) | 99,6% | 75,4% |
| `comorbidade7` | Doença renal crônica (`RENAL`) | 99,9% | 91,9% |

Nas colunas raras, o 2º melhor campo também concorda muito (ambas são quase
sempre 0); o que decide é a diferença, presente em todas. Na ficha, 1 = sim,
2 = não e 9 = ignorado; aqui, 1 corresponde a "sim", e "não" e "ignorado" viram 0.

**Sociodemográficas**, com a mesma técnica:

- **Sexo:** 99,0% de concordância; **gestante:** 100%; **idade:** idêntica em
  93,6% (a idade da ficha é codificada em horas, dias, meses ou anos).
- **Raça/cor:** os códigos 1 a 5 seguem a ordem do IBGE: 2.099 dos 2.127 com
  código 1 são brancos no SINAN, 173 de 175 pretos, 36 de 39 amarelos, 1.100 de
  1.120 pardos e 17 de 17 indígenas.
- **UF:** em todos os códigos com pacientes ligados, a UF de residência mais
  comum é a prevista pela ordem alfabética das siglas, com 90% a 100% nas UFs
  com 25 ou mais pacientes (SP 98%, MG 99%, PR 96%, SC 96%, RS 98%). O código 22
  (RR) não teve paciente ligado.

## Consequências para a modelagem

- O recorte é de casos graves e internados: a mortalidade é alta em todas as
  idades e não há subgrupo de risco quase nulo.
- Os sintomas clássicos (febre, cefaleia, mialgia, dor retro-orbital) aparecem
  com menor óbito (OR abaixo de 1 na EDA). Provavelmente refletem o
  preenchimento: a ficha completa é mais comum em quadros que seguem o curso
  típico da dengue.
- O que mais separa óbito de sobrevida nesses pacientes são os sinais de choque
  (pulso fraco, extremidades frias, hipotensão), que não estão entre as 26
  colunas. Ver "Análise de erros e limites do modelo" em `documentation.md`.
- O significado das comorbidades é usado nos atributos derivados opcionais
  (`uf_feature` com `comorbidades`, em `documentation.md`).

## Uso permitido deste conhecimento

O regulamento exige que as decisões sejam tomadas "sem acesso aos rótulos
verdadeiros do conjunto de teste final", e o conjunto de teste (1.605 casos)
provavelmente vem da mesma base pública. Consultada por e-mail, a organização respondeu que é
permitido consultar os microdados do SINAN para entender os dados, desde que nada
seja copiado nem entregue ao modelo. Neste projeto:

- **Feito, só com linhas de treino:** o significado das colunas, a análise dos
  erros e a análise de choque, todas descritivas.
- **Não feito:** nenhum registro, agregado, rótulo ou atributo derivado do SINAN
  entra no treinamento, no ajuste, no limiar ou na submissão, e nenhuma linha de
  teste foi procurada nos microdados.

## Reprodução

Os microdados (`DENGBR23.csv.zip` a `DENGBR25.csv.zip`, OpenDataSUS, alguns GB)
ficam fora do projeto. Os scripts recebem a raiz do projeto e a pasta com os
arquivos:

```bash
uv run python -I eda/sinan/sinan_match.py . /caminho/fora/do/projeto     # assinatura e ligação; grava o cache
uv run python -I eda/sinan/sinan_columns.py . /caminho/fora/do/projeto   # coluna a coluna
uv run python -I eda/sinan/sinan_errors.py . /caminho/fora/do/projeto    # perfil dos erros do LightGBM
```
