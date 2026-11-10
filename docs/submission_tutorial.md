# Generating the submission (event day, 10 Nov 2026)

Bruno's entry (LightGBM + XGBoost, `eramia-II`), run on a lab computer through Google Colab. The default is the fixed threshold 0.168; the `--cura 6` version is used only if the organisers say yes in the room.

## Today's schedule

| Time | What |
|---|---|
| 9:00 | At least one of us in **room 206, building 3, UFCSPA**, with proof of ERAMIA-RS 2026 registration (checked on arrival; no registered member means disqualification). The test file and submission links are released |
| 9:00–11:30 | Run and submit, in person, from inside room 206. Whoever runs it stays in the room the whole time |
| **11:30** | **Submissions close.** Late entries are not considered |
| After 11:30 | The organisers present the dataset |
| 11 Nov, 16:30 | Award ceremony, Teatro Moacyr Scliar, building 2 |

## What you submit

1. `submissao.csv`, with exactly `id,prob,desfecho`, one row per test record.
2. The zip matching the threshold used: `eramia-II.zip` (0.168) or `eramia-II_cura6.zip` (`--cura 6`).

Both zips are in `eramia-II/dist/`. Each holds only what reproduces the final model: `predict.py`, the four modules it uses (`src/eramia/`), the training file, `requirements.txt` (plus `pyproject.toml` and `uv.lock` for uv), `README.md` and the descriptive document `docs/solucao.md`. The two differ only in `README.md` and `docs/solucao.md`, which describe their own threshold. Nothing in them mentions the data's original source.

## Before 9:00

1. **Upload to Google Drive**, in a folder `MyDrive/eramia`: `eramia-II.zip`, `eramia-II_cura6.zip` and `submissao_colab.ipynb` (all in `eramia-II/dist/`).
2. **Open `submissao_colab.ipynb` in Colab** and run cells 1 to 4. Cell 2 stops if Colab's Python is older than 3.12 (see plan B below).
3. **Machine check (cell 4)** prints a line such as `9 cura | 58a6a1f44e203d9b`. That reference came from a Mac; the machine Bruno's fits came from is Linux. Ask Bruno to run the same check on his machine, from inside his `eramia-II` folder, and send you the line it prints:

   ```bash
   uv run python -c "import pandas as pd; d=pd.read_csv('data/final_treino_val.csv'); d.head(1605).assign(DESFECHO=float('nan')).rename(columns={'ID':'id','DESFECHO':'desfecho'}).to_csv('check_teste.csv', index=False)"
   uv run python predict.py check_teste.csv check_sub.csv
   uv run python -c "import pandas as pd, hashlib; s=pd.read_csv('check_sub.csv'); print(int((s.desfecho==0).sum()), 'cura |', hashlib.sha256(s.to_csv(index=False).encode()).hexdigest()[:16])"
   ```

   Then compare:
   - identical: go ahead;
   - different hash but the same cura count: small floating-point differences, acceptable;
   - different cura count: the machine moves a patient across the threshold. Tell Bruno before 9:00 and decide together; don't switch machines on the day.

## At the event

1. **Ask the organisers about `--cura 6`** before running anything: "Can the threshold be set so that exactly 6 test records get desfecho 0, with the number 6 chosen on training data?" Only a clear yes counts. If yes, set `CURA6 = True` in cell 1 and rerun cells 1 to 4.
2. **Download `teste.csv`** from the organisers' link.
3. **Run cell 5** and choose `teste.csv` when the upload button appears.
4. **Run cell 6.** It prints how many rows got desfecho 0: around 5 to 8 with 0.168 (it can be lower on harder patients), exactly 6 with `--cura 6`. It stops with an error if the file breaks a format rule.
5. **Run cell 7.** It saves `submissao.csv` to Drive and downloads it together with the matching zip.
6. **Submit** both files through the organisers' link, well before 11:30.

## Rules for the day

- **Submit what `predict.py` wrote,** even if the count looks surprising, including 0. Changing the threshold after seeing `teste.csv` would mean choosing it on the test file, which section 3 of the rules reserves for the training set.
- **Choose between 0.168 and `--cura 6` only by the organisers' answer.** No clear yes means 0.168.
- **Submit the zip that matches the threshold used.**
- **Don't edit the code, the notebook's cells 2 to 7 or the data on the day.**

## If something goes wrong

| Problem | Fix |
|---|---|
| Cell 2: Python older than 3.12 | Plan B: in a new cell run `!pip install -q uv`, then `!uv venv /content/venv --python 3.12` and `!uv pip install --python /content/venv/bin/python -r /content/eramia-II/requirements.txt`, and replace `python` with `/content/venv/bin/python` in cells 4 and 6 |
| Cell 3: warnings about conflicts with Colab packages | Ignore them; the scripts run in their own process. Check that the printed versions are lightgbm 4.7.0, xgboost 3.4.1, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4 |
| `predict.py` warns about library versions | Rerun cell 3, then the cell that warned |
| Drive won't mount, or the zip isn't found | Check the folder is `MyDrive/eramia`, or upload the zip with the file button on the left and change `PASTA` to `/content` |
| Format error from `predict.py` | Don't patch the output. Check that the test file has an `id` column and the same 26 predictors as the training file |
| Colab unavailable on the lab computer | Any computer with Python 3.12+: unzip, `pip install -r requirements.txt`, `python predict.py teste.csv submissao.csv` (add `--cura 6` only after a yes) |
