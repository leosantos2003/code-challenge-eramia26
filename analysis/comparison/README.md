# Comparação com a entrada do eramia-II

Scripts e resultados por trás de [`docs/model_choice_evidence.md`](../../docs/model_choice_evidence.md), guardados como foram rodados em 9/11/2026. Nada aqui alimenta o treinamento ou a submissão.

Os scripts esperam o repositório do eramia-II clonado em `eramia-II/` na raiz (fora do git, em `.git/info/exclude`) e o cache de OOF de `artifacts/rehearsal/oof/` (também fora do git). Os que importam o código do eramia-II rodam no ambiente fixado dele (`cd eramia-II && uv run --frozen python -I <script>`); os demais, no ambiente deste projeto (`uv run python <script>`).

| Pasta ou arquivo | O que tem |
| --- | --- |
| `seeds.py`, `seed_oof/` | Regra de faixas corrigida; XGBoost t3657 contra t216 em 5 sementes; a receita LightGBM + XGBoost com 5 sementes |
| `shift.py`, `shift/` | Estados retidos (SP, PR, MG, GO, SC, RS) e deslocamento uniforme de risco |
| `all_h2h.py`, `doc_nums.py` | Confrontos usados na documentação |
| `theirs/run_theirs.py`, `oof_theirs.npy`, `state_*.npy` | O modelo do eramia-II nas nossas dobras e nos estados retidos |
| `theirs/score.py`, `robust.py`, `nested.py` | Confronto com os limiares reais, dobras novas, limiares trocados, campo, seleção aninhada |
| `theirs/fresh_*.py`, `fresh_*.npy` | Previsões em dobras novas (sementes 101, 202, 303) |
| `theirs/ablation.py`, `his_members.py`, `his_lgb_bal.py`, `our_xgb_spw1.py` | Troca de membros e efeito dos pesos de classe |
| `theirs/his_field.py`, `A7.npy` | Nossas entradas no campo de 72 oponentes do eramia-II |
| `theirs/ens_both.py`, `final_cmp.py` | Blend das duas equipes; comparação de ~10 a ~14 "cura" |
| `years/years.npy`, `splits.py` | Ano de cada linha, reconstruído de `eramia-II/results/by_year/final.npz` (ligação SINAN dele; só medição) |
| `years/*_years.py`, `*.npz` | Previsões das duas entradas e de cada membro em cada divisão por ano |
| `years/score_years.py`, `field_years*.py/.csv` | Confronto e campo de 72 oponentes em anos posteriores |
| `years/ensembles.py/.csv`, `singles.py/.csv` | Conjuntos pré-registrados e modelos isolados nos três testes |

As previsões das duas equipes vêm só do treino (`final_treino_val.csv`). As previsões do repositório público de Pedro Haubert foram lidas apenas para o confronto descrito no documento e não estão aqui.
